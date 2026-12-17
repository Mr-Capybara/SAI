"""
E4 组合回测：基准池 vs 基准池+新因子，逐年滚动，扣成本。

从 E1 增量方法的结果中提取通过闸门的因子，构建组合并回测。
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch

from src.engine.operators import set_device, ts_delta, ts_delay, ts_mean, ts_std
from src.engine.gp_engine import build_pset, compile_expr, evaluate_expr, expr_to_string
from src.evaluation.fast_eval import fast_rank_ic_series

warnings.filterwarnings("ignore")
set_device("cpu")

INPUT_NAMES = ["open_adj","high_adj","low_adj","close_adj",
               "vol","amount","turnover_rate_f","total_mv"]


def load_full_panel(max_stocks=800):
    """加载全时段面板。"""
    panel = pd.read_parquet("data_store/processed/panel.parquet")
    # 取活跃股票
    counts = panel[(panel["trade_date"]>="20170101")&(panel["trade_date"]<="20241231")].groupby("ts_code")["trade_date"].count()
    stocks = sorted(counts.nlargest(max_stocks).index.tolist())
    panel = panel[panel["ts_code"].isin(stocks)]
    return panel, stocks


def build_tensors(panel, stocks, start, end):
    """构建一个时间段的张量。"""
    df = panel[(panel["trade_date"] >= start) & (panel["trade_date"] <= end)]
    dates = sorted(df["trade_date"].unique())
    def to_t(col):
        return torch.tensor(df.pivot(index="trade_date",columns="ts_code",values=col).reindex(index=dates,columns=stocks).values.astype(np.float32))

    inputs = {n: to_t(n) for n in INPUT_NAMES}
    fwd = to_t("fwd_ret_5d")
    close_adj = to_t("close_adj")
    tradable = to_t("tradable").bool()
    buyable = to_t("buyable").bool()
    vwap_adj = to_t("vwap_adj")

    # 基准因子
    close = inputs["close_adj"]
    base = torch.stack([
        inputs["total_mv"].log(),
        ts_delta(close,5)/(ts_delay(close,5)+1e-10),
        ts_delta(close,10)/(ts_delay(close,10)+1e-10),
        ts_delta(close,20)/(ts_delay(close,20)+1e-10),
        inputs["turnover_rate_f"],
        ts_mean(inputs["turnover_rate_f"],20),
        ts_std(ts_delta(close,1)/(ts_delay(close,1)+1e-10),20),
    ], dim=2)

    return {
        "inputs": inputs, "fwd": fwd, "base": base,
        "close": close_adj, "vwap": vwap_adj,
        "tradable": tradable, "buyable": buyable,
        "dates": dates,
    }


def get_passed_factors_from_e1():
    """从 E1 增量方法结果中提取通过闸门的因子表达式。"""
    exprs = set()
    for f in sorted(Path("results/e1").glob("incremental_*.json")):
        with open(f) as fh:
            d = json.load(fh)
        for factor in d.get("top_factors", []):
            t_nw = factor["val_inc"]["t_nw"]
            inc_ic_tr = factor["train_inc"]["mean"]
            inc_ic_val = factor["val_inc"]["mean"]
            # 闸门: |t|>3 且方向一致
            direction_ok = (inc_ic_tr > 0 and inc_ic_val > 0) or (inc_ic_tr < 0 and inc_ic_val < 0)
            if abs(t_nw) > 3 and direction_ok:
                exprs.add(factor["expr"])
    return list(exprs)


def compute_factor_signal(expr_str, inputs, pset):
    """计算单个因子表达式的值。"""
    from deap import gp, creator, base as deap_base
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", deap_base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    try:
        tree = gp.PrimitiveTree.from_string(expr_str, pset)
        func = gp.compile(tree, pset)
        result = func(**inputs)
        if isinstance(result, torch.Tensor) and result.ndim == 2:
            return result
    except Exception:
        pass
    return None


def backtest_topN(signal, fwd_ret, buyable, tradable, dates,
                  top_n=50, cost_bps=7.5):
    """
    Top-N 等权多头组合回测。
    signal: (T, N), 值越大越好
    返回每日超额收益序列。
    """
    T, N = signal.shape
    sig_np = signal.numpy() if isinstance(signal, torch.Tensor) else signal
    fwd_np = fwd_ret.numpy() if isinstance(fwd_ret, torch.Tensor) else fwd_ret
    buy_np = buyable.numpy() if isinstance(buyable, torch.Tensor) else buyable
    trd_np = tradable.numpy() if isinstance(tradable, torch.Tensor) else tradable

    # 每周换仓（每5天）
    portfolio_ret = []
    prev_holdings = np.zeros(N, dtype=bool)

    for t in range(0, T - 5, 5):
        # 选股：tradable 且 buyable，按 signal 排名取 top_n
        valid = trd_np[t] & buy_np[t] & np.isfinite(sig_np[t])
        if valid.sum() < top_n:
            portfolio_ret.append(np.nan)
            continue

        scores = np.where(valid, sig_np[t], -np.inf)
        top_idx = np.argpartition(scores, -top_n)[-top_n:]

        holdings = np.zeros(N, dtype=bool)
        holdings[top_idx] = True

        # 换手成本
        turnover = (holdings != prev_holdings).sum() / (2 * top_n)
        cost = turnover * cost_bps / 10000

        # 5日收益（用 fwd_ret_5d）
        ret_5d = fwd_np[t, top_idx]
        valid_ret = ret_5d[np.isfinite(ret_5d)]
        if len(valid_ret) > 0:
            port_ret = valid_ret.mean() - cost
        else:
            port_ret = -cost

        portfolio_ret.append(port_ret)
        prev_holdings = holdings

    return np.array(portfolio_ret)


def main():
    print("=== E4 组合回测 ===")

    # 1. 获取通过闸门的因子
    passed_exprs = get_passed_factors_from_e1()
    print(f"  通过闸门的因子表达式: {len(passed_exprs)} 个（去重后）")

    if not passed_exprs:
        print("  [ERROR] 没有通过闸门的因子，无法回测")
        return

    # 2. 加载数据
    panel, stocks = load_full_panel(max_stocks=800)
    pset = build_pset(INPUT_NAMES)

    # 3. 逐年回测 2019-2025
    test_years = list(range(2019, 2026))
    results_base = []
    results_enhanced = []

    for year in test_years:
        start = f"{year}0101"
        end = f"{year}1231"
        print(f"\n--- {year} ---")

        data = build_tensors(panel, stocks, start, end)
        T = len(data["dates"])
        if T < 20:
            print(f"  跳过: 数据不足 ({T} 天)")
            continue

        # 基准组合：用基准因子池的 IC 加权信号
        base_np = data["base"].numpy()
        fwd_np = data["fwd"].numpy()
        mask_np = data["tradable"].numpy() & np.isfinite(fwd_np)

        # 简单信号: 基准因子的截面排名均值
        base_signal = np.nanmean(base_np, axis=2)  # (T, N)

        # 增强组合：加入通过闸门的因子
        new_factor_signals = []
        for expr_str in passed_exprs[:20]:  # 最多用20个
            fv = compute_factor_signal(expr_str, data["inputs"], pset)
            if fv is not None:
                new_factor_signals.append(fv.numpy())

        if new_factor_signals:
            # 新因子信号: 截面排名均值
            new_arr = np.stack(new_factor_signals, axis=2)
            new_signal = np.nanmean(new_arr, axis=2)
            # 增强信号 = 基准 + 新因子（等权）
            enhanced_signal = np.nanmean(
                np.stack([base_signal, new_signal], axis=2), axis=2)
        else:
            enhanced_signal = base_signal

        # 计算交易成本（按年份区分印花税）
        # 佣金双边 5bps + 印花税（2023.8.28前 10bps，之后 5bps）
        stamp = 10 if year < 2024 else 5
        cost_bps = 5 + stamp  # 单次换仓的总成本

        # 回测
        ret_base = backtest_topN(base_signal, data["fwd"], data["buyable"],
                                  data["tradable"], data["dates"],
                                  top_n=50, cost_bps=cost_bps)
        ret_enhanced = backtest_topN(enhanced_signal, data["fwd"], data["buyable"],
                                      data["tradable"], data["dates"],
                                      top_n=50, cost_bps=cost_bps)

        v_base = ret_base[np.isfinite(ret_base)]
        v_enh = ret_enhanced[np.isfinite(ret_enhanced)]

        if len(v_base) > 0:
            # 年化（每5天一个收益）
            ann_base = v_base.mean() * 50  # 约 50 个周
            ann_enh = v_enh.mean() * 50
            print(f"  基准组合年化: {ann_base:+.2%}")
            print(f"  增强组合年化: {ann_enh:+.2%}")
            print(f"  提升: {(ann_enh - ann_base):+.2%}")
            results_base.append(ann_base)
            results_enhanced.append(ann_enh)

    # 汇总
    if results_base:
        print(f"\n{'='*50}")
        print(f"E4 汇总 ({len(results_base)} 年)")
        base_arr = np.array(results_base)
        enh_arr = np.array(results_enhanced)
        print(f"  基准年均: {base_arr.mean():+.2%} ± {base_arr.std():.2%}")
        print(f"  增强年均: {enh_arr.mean():+.2%} ± {enh_arr.std():.2%}")
        print(f"  提升年均: {(enh_arr - base_arr).mean():+.2%}")

        out = {
            "years": test_years[:len(results_base)],
            "base_annual": [float(x) for x in results_base],
            "enhanced_annual": [float(x) for x in results_enhanced],
            "n_factors": len(passed_exprs),
        }
        out_dir = Path("results/e4"); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "backtest.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"  结果已保存: results/e4/backtest.json")


if __name__ == "__main__":
    main()
