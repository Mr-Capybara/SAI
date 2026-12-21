"""
共享数据加载：E1/E2/E3 统一使用，保证口径一致。

- 只读取需要的列和日期范围（降低内存，便于多进程并行）
- 特征带预热历史（WARMUP_DAYS 个交易日），标签只在目标期内
- 标签净化：exit_date 晚于期末的标签置 NaN，防止跨期泄漏
- tradable 缺失视为 False（股票当日无行情）
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.engine.operators import ts_delta, ts_delay, ts_mean, ts_std

PANEL_PATH = "data_store/processed/panel.parquet"
CACHE_DIR = "data_store/cache"  # 面板重建后需清空
INPUT_NAMES = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]
BASE_NAMES = ["log_mv", "rev5", "rev10", "rev20",
              "turnover", "turnover_20d", "vol_20d"]
WARMUP_DAYS = 250  # 深度 4 的嵌套时序算子最多需要约 4×60 天


def compute_base(inputs: dict) -> torch.Tensor:
    """7 个基准因子，(T, N, 7)。"""
    close = inputs["close_adj"]
    tr = inputs["turnover_rate_f"]
    base_list = [
        inputs["total_mv"].log(),
        ts_delta(close, 5) / (ts_delay(close, 5) + 1e-10),
        ts_delta(close, 10) / (ts_delay(close, 10) + 1e-10),
        ts_delta(close, 20) / (ts_delay(close, 20) + 1e-10),
        tr,
        ts_mean(tr, 20),
        ts_std(ts_delta(close, 1) / (ts_delay(close, 1) + 1e-10), 20),
    ]
    return torch.stack(base_list, dim=2)


def _read(start, end):
    cols = ["ts_code", "trade_date", "fwd_ret_5d", "tradable", "exit_date"] + INPUT_NAMES
    return pd.read_parquet(PANEL_PATH, columns=cols,
                           filters=[("trade_date", ">=", start),
                                    ("trade_date", "<=", end)])


def _prev_trading_day(df_dates, start, n):
    """返回 start 之前第 n 个交易日（df_dates 为已排序交易日）。"""
    idx = np.searchsorted(df_dates, start, side="left")
    return df_dates[max(0, idx - n)]


def build_period(df, stocks, start, end, dates_all):
    """
    构建一个期间的张量。
    df: 包含预热期在内的原始行；只有 [start, end] 内的行进入输出。
    返回 dict(inputs, fwd, mask, base, dates)，特征在预热历史上计算后截取。
    """
    warm_start = _prev_trading_day(dates_all, start, WARMUP_DAYS)
    sub = df[(df["trade_date"] >= warm_start) & (df["trade_date"] <= end)]
    dates = sorted(sub["trade_date"].unique())
    keep = np.array([d >= start for d in dates])

    def pivot(col, dtype=np.float32):
        pv = sub.pivot(index="trade_date", columns="ts_code", values=col)
        return pv.reindex(index=dates, columns=stocks)

    inputs_full = {n: torch.tensor(pivot(n).values.astype(np.float32))
                   for n in INPUT_NAMES}
    k = torch.tensor(keep)
    base = compute_base(inputs_full)[k]   # 在预热历史上计算，再截取目标期
    out_dates = [d for d, kk in zip(dates, keep) if kk]

    fwd = pivot("fwd_ret_5d").values[keep].astype(np.float32)
    exit_d = pivot("exit_date").values[keep]
    # 标签净化：持有期结束日晚于期末 → 标签不可用
    exit_ok = pd.DataFrame(exit_d).fillna("99999999").astype(str).values <= end
    fwd = np.where(exit_ok, fwd, np.nan).astype(np.float32)

    trad = pivot("tradable").fillna(False).astype(bool).values[keep]
    fwd_t = torch.tensor(fwd)
    mask = torch.tensor(trad) & torch.isfinite(fwd_t)

    # 候选表达式必须在 inputs_full 上求值后再用 keep 截取，否则时序算子在期初全是 NaN
    return {"inputs_full": inputs_full, "keep": k, "fwd": fwd_t, "mask": mask,
            "tradable": torch.tensor(trad), "base": base, "dates": out_dates}


def eval_on(func, period):
    """在带预热的输入上求值表达式并截取目标期；失败返回 None。"""
    try:
        out = func(**period["inputs_full"])
    except Exception:
        return None
    if not isinstance(out, torch.Tensor) or out.ndim != 2:
        return None
    out = out[period["keep"]]
    if torch.isfinite(out).float().mean().item() < 0.1:
        return None
    return out.numpy()


MIN_COVERAGE = 0.95  # 训练期行情记录完整度下限


def select_stocks(df, start, end, max_stocks):
    """
    股票池（只用训练期信息）：训练期记录完整度 ≥ MIN_COVERAGE 的股票中，
    按训练期日均成交额取前 max_stocks 只（流动性最好的股票）。
    旧实现按记录数取前 N，满记录股票大量并列时按代码顺序截断，会只选到深市股票。
    """
    tr = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
    n_days = tr["trade_date"].nunique()
    g = tr.groupby("ts_code")
    stat = pd.DataFrame({"n": g["trade_date"].count(), "amt": g["amount"].mean()})
    stat = stat[stat["n"] >= MIN_COVERAGE * n_days]
    if max_stocks:
        stat = stat.sort_values(["amt", "n"], ascending=False, kind="mergesort")
        return sorted(stat.index[:max_stocks].tolist())
    return sorted(stat.index.tolist())


def load_windows(train_start, train_end, val_start, val_end,
                 max_stocks=800, test_end=None):
    """
    加载训练/验证（可选测试）期。股票池只由训练期决定。
    test_end 给定时额外返回 test 期 = (val_end, test_end]。
    """
    end = test_end or val_end
    cache = Path(CACHE_DIR) / f"{train_start}_{val_end}_{test_end}_{max_stocks}.pt"
    if cache.exists():
        obj = torch.load(cache, weights_only=False)
        return obj["data"], INPUT_NAMES, obj["stocks"]
    # 预热需要训练期前 WARMUP_DAYS 个交易日，往前读 2 年（约 480 个交易日）
    read_start = str(int(train_start[:4]) - 2) + train_start[4:]
    df = _read(read_start, end)
    dates_all = np.array(sorted(df["trade_date"].unique()))
    stocks = select_stocks(df, train_start, train_end, max_stocks)
    df = df[df["ts_code"].isin(stocks)]

    data = {
        "train": build_period(df, stocks, train_start, train_end, dates_all),
        "val": build_period(df, stocks, val_start, val_end, dates_all),
    }
    if test_end:
        test_start = dates_all[np.searchsorted(dates_all, val_end, side="right")]
        data["test"] = build_period(df, stocks, test_start, test_end, dates_all)

    for p, d in data.items():
        print(f"  {p}: {len(d['dates'])}天 {d['dates'][0]}~{d['dates'][-1]}, "
              f"有效标签 {d['mask'].float().mean().item():.1%}")
    print(f"  股票: {len(stocks)}只, 基准池: {len(BASE_NAMES)}个")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    torch.save({"data": data, "stocks": stocks}, tmp)
    tmp.rename(cache)
    return data, INPUT_NAMES, stocks


def eval_expr(expr: str, period, pset):
    """
    按表达式文本在某期间上求值，与生成算法无关。
    'ag:' 前缀为 AlphaGen 表达式，其余为 DEAP(GP) 表达式。失败返回 None。
    """
    try:
        if expr.startswith("ag:"):
            from src.engine.alphagen_adapter import eval_ag_expr
            return eval_ag_expr(expr[3:], period)
        from deap import gp as deap_gp
        func = deap_gp.compile(deap_gp.PrimitiveTree.from_string(expr, pset), pset)
        return eval_on(func, period)
    except Exception:
        return None
