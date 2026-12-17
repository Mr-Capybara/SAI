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


def get_factors_for_year(test_year):
    """获取特定测试年份对应的通过闸门的因子（来自对应窗口的E1结果）。"""
    # 测试年 = 验证年，对应的 E1 文件名格式: incremental_seed*_{train_start}_{val_end}.json
    # val_end = test_year 年末
    val_end = f"{test_year}1231"
    exprs = {}
    for f in Path("results/e1").glob(f"incremental_*_{val_end}.json"):
        with open(f) as fh:
            d = json.load(fh)
        for factor in d.get("top_factors", []):
            t_nw = factor["val_inc"]["t_nw"]
            inc_tr = factor["train_inc"]["mean"]
            inc_val = factor["val_inc"]["mean"]
            direction_ok = (inc_tr > 0 and inc_val > 0) or (inc_tr < 0 and inc_val < 0)
            if abs(t_nw) > 3 and direction_ok:
                expr = factor["expr"]
                direction = 1 if inc_val > 0 else -1
                if expr not in exprs:
                    exprs[expr] = direction
    return list(exprs.items())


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


def backtest_long_short(signal, fwd_ret, tradable, dates,
                        top_n=50, cost_bps=7.5):
    """
    多空组合回测：做多 Top-N，做空 Bottom-N，等权。
    返回每个换仓周期的多空收益序列。
    """
    T, N = signal.shape
    sig_np = signal if isinstance(signal, np.ndarray) else signal.numpy()
    fwd_np = fwd_ret if isinstance(fwd_ret, np.ndarray) else fwd_ret.numpy()
    trd_np = tradable if isinstance(tradable, np.ndarray) else tradable.numpy()

    portfolio_ret = []

    for t in range(0, T - 5, 5):
        valid = trd_np[t] & np.isfinite(sig_np[t]) & np.isfinite(fwd_np[t])
        idx = np.where(valid)[0]
        if len(idx) < 2 * top_n:
            portfolio_ret.append(np.nan)
            continue

        scores = sig_np[t, idx]
        sorted_pos = scores.argsort()

        long_idx = idx[sorted_pos[-top_n:]]   # Top
        short_idx = idx[sorted_pos[:top_n]]    # Bottom

        long_ret = fwd_np[t, long_idx]
        short_ret = fwd_np[t, short_idx]

        ls_ret = np.nanmean(long_ret) - np.nanmean(short_ret)
        ls_ret -= cost_bps / 10000 * 2  # 双边成本（做多和做空各一次换仓）

        portfolio_ret.append(ls_ret)

    return np.array(portfolio_ret)


def cs_rank_np(x):
    """截面排名百分比，NaN 保持。(T, N) -> (T, N)"""
    out = np.full_like(x, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        valid = np.isfinite(row)
        if valid.sum() < 5:
            continue
        vals = row[valid]
        ranks = np.empty_like(vals)
        ranks[vals.argsort()] = np.arange(len(vals), dtype=np.float64)
        ranks /= max(len(vals) - 1, 1)
        out[t, valid] = ranks
    return out


def main():
    print("=== E4 组合回测 ===")

    # 1. 预检：确认至少有一些 E1 增量结果
    any_factors = any(get_factors_for_year(y) for y in range(2018, 2025))
    if not any_factors:
        print("  [ERROR] 没有通过闸门的因子，无法回测")
        return

    # 2. 加载数据
    panel, stocks = load_full_panel(max_stocks=800)
    pset = build_pset(INPUT_NAMES)

    # 3. 逐年回测 2019-2025（走前窗口：用去年的E1结果选因子）
    # E1 验证年 = 回测年的前一年
    # 例如回测 2020 → 用 val_end=20191231 的 E1 结果
    test_years = list(range(2019, 2026))
    yearly_results = []

    for year in test_years:
        start = f"{year}0101"
        end = f"{year}1231"
        # 用前一年的 E1 验证结果选因子（无前视偏差）
        factor_year = year - 1
        passed = get_factors_for_year(factor_year)
        print(f"\n--- {year} (因子来自 {factor_year} 年验证) ---")
        print(f"  通过闸门的因子: {len(passed)} 个")

        data = build_tensors(panel, stocks, start, end)
        T = len(data["dates"])
        if T < 20:
            print(f"  跳过: 数据不足 ({T} 天)")
            continue

        # 基准信号：用前一年数据判断每个基准因子的IC方向（无前视偏差）
        prev_start = f"{year-1}0101"
        prev_end = f"{year-1}1231"
        prev_data = build_tensors(panel, stocks, prev_start, prev_end)
        prev_base_np = prev_data["base"].numpy()
        prev_fwd_np = prev_data["fwd"].numpy()
        prev_mask = prev_data["tradable"].numpy().astype(bool) & np.isfinite(prev_fwd_np)

        base_np = data["base"].numpy()
        K = base_np.shape[2]
        base_ranks = []
        from scipy.stats import spearmanr as _sp
        for k in range(K):
            ranked = cs_rank_np(base_np[:, :, k])
            # 在前一年数据上算IC方向
            prev_ranked = cs_rank_np(prev_base_np[:, :, k])
            ics = []
            for t in range(len(prev_data["dates"])):
                valid = prev_mask[t] & np.isfinite(prev_ranked[t])
                idx_v = np.where(valid)[0]
                if len(idx_v) < 30:
                    continue
                c, _ = _sp(prev_ranked[t, idx_v], prev_fwd_np[t, idx_v])
                if np.isfinite(c):
                    ics.append(c)
            if ics and np.mean(ics) < 0:
                ranked = 1.0 - ranked
            base_ranks.append(ranked)
        base_signal = np.nanmean(np.stack(base_ranks, axis=2), axis=2)

        # 新因子信号：截面排名后按 IC 方向对齐，再取均值
        new_ranks = []
        n_valid_factors = 0
        for expr_str, direction in passed[:30]:  # 最多用30个
            fv = compute_factor_signal(expr_str, data["inputs"], pset)
            if fv is None:
                continue
            ranked = cs_rank_np(fv.numpy())
            if direction < 0:
                ranked = 1.0 - ranked  # 反转方向
            new_ranks.append(ranked)
            n_valid_factors += 1

        if new_ranks:
            new_signal = np.nanmean(np.stack(new_ranks, axis=2), axis=2)
            # 增强信号 = 0.5*基准 + 0.5*新因子
            enhanced_signal = 0.5 * base_signal + 0.5 * new_signal
        else:
            enhanced_signal = base_signal
            n_valid_factors = 0

        # 交易成本
        stamp = 10 if year < 2024 else 5
        cost_bps = 5 + stamp

        # 回测（多空）
        ret_base = backtest_long_short(base_signal, data["fwd"],
                                        data["tradable"], data["dates"],
                                        top_n=50, cost_bps=cost_bps)
        ret_enhanced = backtest_long_short(enhanced_signal, data["fwd"],
                                            data["tradable"], data["dates"],
                                            top_n=50, cost_bps=cost_bps)

        v_base = ret_base[np.isfinite(ret_base)]
        v_enh = ret_enhanced[np.isfinite(ret_enhanced)]

        if len(v_base) > 0:
            # 年化：复利
            cum_base = np.prod(1 + v_base) - 1
            cum_enh = np.prod(1 + v_enh) - 1
            n_periods = len(v_base)
            ann_factor = 50 / n_periods  # 年化倍数
            ann_base = (1 + cum_base) ** ann_factor - 1
            ann_enh = (1 + cum_enh) ** ann_factor - 1

            print(f"  新因子数: {n_valid_factors}")
            print(f"  基准组合年化: {ann_base:+.2%}")
            print(f"  增强组合年化: {ann_enh:+.2%}")
            print(f"  提升: {(ann_enh - ann_base):+.2%}")
            yearly_results.append({
                "year": year, "ann_base": ann_base, "ann_enh": ann_enh,
                "n_factors": n_valid_factors,
            })

    # 汇总
    if yearly_results:
        print(f"\n{'='*50}")
        print(f"E4 汇总 ({len(yearly_results)} 年)")
        base_arr = np.array([r["ann_base"] for r in yearly_results])
        enh_arr = np.array([r["ann_enh"] for r in yearly_results])
        diff = enh_arr - base_arr
        print(f"  基准年均: {base_arr.mean():+.2%} ± {base_arr.std():.2%}")
        print(f"  增强年均: {enh_arr.mean():+.2%} ± {enh_arr.std():.2%}")
        print(f"  提升年均: {diff.mean():+.2%} ± {diff.std():.2%}")
        print(f"  提升为正的年数: {(diff > 0).sum()}/{len(diff)}")

        out = {
            "yearly": yearly_results,
            "summary": {
                "base_mean": float(base_arr.mean()),
                "enhanced_mean": float(enh_arr.mean()),
                "improvement_mean": float(diff.mean()),
                "improvement_positive_years": int((diff > 0).sum()),
            }
        }
        out_dir = Path("results/e4"); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "backtest.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"  结果已保存: results/e4/backtest.json")


if __name__ == "__main__":
    main()
