"""
评估框架校验：用 A 股已有公认结论的因子验证评估工具的正确性。

预期：
- 5日反转：显著裸 IC（负值，因为短期反转为负相关），增量 IC 应较低（被基准池吸收）
- 换手率：显著裸 IC
- Amihud 非流动性：应有增量 IC（流动性维度独立于动量和反转）
"""

import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import numpy as np
import pandas as pd
from src.evaluation import rank_ic_series, ic_summary, newey_west_t, incremental_ic_series, fama_macbeth, factor_turnover
from src.engine.operators import ts_delta, ts_delay, ts_mean, cs_zscore, set_device
import torch

# =========================================================
# 加载数据
# =========================================================
print("=== 加载面板 ===")
panel = pd.read_parquet("data_store/processed/panel.parquet")

# 用 2018-2021 做校验（训练期范围）
panel = panel[(panel["trade_date"] >= "20180101") & (panel["trade_date"] <= "20211231")]
dates = sorted(panel["trade_date"].unique())
stocks = sorted(panel["ts_code"].unique())
T, N = len(dates), len(stocks)
print(f"  校验期: {dates[0]} ~ {dates[-1]}, {T} 天, {N} 只股票")

def to_matrix(col):
    pivot = panel.pivot(index="trade_date", columns="ts_code", values=col)
    pivot = pivot.reindex(index=dates, columns=stocks)
    return pivot

# 核心矩阵
close_adj = to_matrix("close_adj")
fwd_ret = to_matrix("fwd_ret_5d")
tradable = to_matrix("tradable").fillna(False).astype(bool)
turnover_f = to_matrix("turnover_rate_f")
amount_m = to_matrix("amount")
vol_m = to_matrix("vol")
total_mv = to_matrix("total_mv")

print(f"  close_adj finite: {close_adj.notna().mean().mean():.2%}")
print(f"  fwd_ret finite: {fwd_ret.notna().mean().mean():.2%}")
print(f"  tradable: {tradable.mean().mean():.2%}")

# =========================================================
# 构造测试因子
# =========================================================
print("\n=== 构造测试因子 ===")

# 1. 5日反转
rev5 = close_adj.pct_change(5)
print(f"  rev5 finite: {rev5.notna().mean().mean():.2%}")

# 2. 换手率
turnover = turnover_f.copy()
print(f"  turnover finite: {turnover.notna().mean().mean():.2%}")

# 3. Amihud 非流动性 (20日均)
daily_ret = close_adj.pct_change(1)
illiq_daily = daily_ret.abs() / (amount_m + 1e-10)
amihud_20 = illiq_daily.rolling(20, min_periods=10).mean()
print(f"  amihud_20 finite: {amihud_20.notna().mean().mean():.2%}")

# 4. 对数市值
log_mv = np.log(total_mv + 1)

# =========================================================
# 裸 IC 检验
# =========================================================
print("\n=== 裸 Rank IC ===")
mask_df = tradable & fwd_ret.notna()

for name, factor_df in [("rev5", rev5), ("turnover", turnover), ("amihud_20", amihud_20), ("log_mv", log_mv)]:
    ic = rank_ic_series(factor_df, fwd_ret, mask_df)
    s = ic_summary(ic)
    t_nw = newey_west_t(ic)
    print(f"  {name:12s}: mean_IC={s['mean']:+.4f}, ICIR={s['icir']:+.3f}, "
          f"t_nw={t_nw:+.2f}, pct_pos={s['pct_positive']:.1%}, n={s['n']}")

# =========================================================
# 增量 IC 检验（控制 log_mv + rev5 + turnover）
# =========================================================
print("\n=== 增量 IC（控制 log_mv + rev5 + turnover）===")

# 构造基准因子矩阵 (T, N, K)
base_list = [log_mv.values, rev5.values, turnover.values]
base_arr = np.stack(base_list, axis=2).astype(np.float32)
mask_arr = mask_df.values
fwd_arr = fwd_ret.values.astype(np.float32)

for name, factor_df in [("rev5", rev5), ("turnover", turnover), ("amihud_20", amihud_20)]:
    f_arr = factor_df.values.astype(np.float32)
    inc_ic = incremental_ic_series(f_arr, fwd_arr, base_arr, mask_arr)
    valid = inc_ic[np.isfinite(inc_ic)]
    if len(valid) > 20:
        mean_ic = valid.mean()
        std_ic = valid.std(ddof=1)
        icir = mean_ic / std_ic if std_ic > 0 else 0
        t_nw = newey_west_t(pd.Series(valid))
        print(f"  {name:12s}: inc_mean_IC={mean_ic:+.4f}, inc_ICIR={icir:+.3f}, t_nw={t_nw:+.2f}, n={len(valid)}")
    else:
        print(f"  {name:12s}: 有效天数不足")

# =========================================================
# Fama-MacBeth 检验
# =========================================================
print("\n=== Fama-MacBeth（amihud_20 控制 log_mv+rev5+turnover）===")
fm = fama_macbeth(fwd_arr, amihud_20.values.astype(np.float32), base_arr, mask_arr)
print(f"  coef_mean={fm['coef_mean']:.6f}, t_nw={fm['t_nw']:.2f}, n_days={fm['n_days']}")

print("\n=== 校验完成 ===")
