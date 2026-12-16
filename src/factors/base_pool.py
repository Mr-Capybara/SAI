"""
基准因子池定义。

这些因子代表"已经拥挤的现有因子库"，新挖掘的因子必须在控制这些因子后
仍然具有增量预测力。

基准池在挖掘前锁定，不可事后调整。
"""

import numpy as np
import torch
from src.engine.operators import (
    ts_mean, ts_std, ts_delta, ts_delay, ts_rank, ts_max, ts_min,
    cs_rank, cs_zscore,
)


def compute_base_factors(
    close: torch.Tensor,
    open_: torch.Tensor,
    high: torch.Tensor,
    low: torch.Tensor,
    vol: torch.Tensor,
    amount: torch.Tensor,
    turnover: torch.Tensor,
    total_mv: torch.Tensor,
) -> tuple[torch.Tensor, list[str]]:
    """
    计算基准因子池。

    所有输入为 (T, N) 的后复权张量。
    返回 (T, N, K) 的基准因子张量和因子名列表。
    """
    factors = []
    names = []

    def add(name, tensor):
        factors.append(cs_zscore(tensor))
        names.append(name)

    # --- 市值 ---
    add("log_mv", total_mv.log())

    # --- 反转 (短期 5/10/20 日) ---
    for w in [5, 10, 20]:
        ret = ts_delta(close, w) / (ts_delay(close, w) + 1e-10)
        add(f"reversal_{w}d", ret)

    # --- 动量 (60/120 日，跳过最近 20 日) ---
    for w, skip in [(60, 20), (120, 20)]:
        past = ts_delay(close, skip)
        far_past = ts_delay(close, w)
        mom = (past - far_past) / (far_past + 1e-10)
        add(f"momentum_{w}d_skip{skip}", mom)

    # --- 波动率 ---
    daily_ret = ts_delta(close, 1) / (ts_delay(close, 1) + 1e-10)
    for w in [20, 60]:
        add(f"volatility_{w}d", ts_std(daily_ret, w))

    # --- 换手率 ---
    add("turnover_raw", turnover)
    add("turnover_20d_mean", ts_mean(turnover, 20))

    # --- Amihud 非流动性 ---
    # |ret| / amount，日均
    abs_ret = daily_ret.abs()
    illiq = abs_ret / (amount + 1e-10)
    add("amihud_20d", ts_mean(illiq, 20))

    # --- 量价背离 ---
    # 20 日价格与成交量的相关系数
    from src.engine.operators import ts_corr
    add("pv_corr_20d", ts_corr(close, vol, 20))

    # --- 振幅 ---
    amp = (high - low) / (close + 1e-10)
    add("amplitude_20d", ts_mean(amp, 20))

    # --- 高低价位 ---
    high_20 = ts_max(high, 20)
    low_20 = ts_min(low, 20)
    add("high_low_ratio_20d", (close - low_20) / (high_20 - low_20 + 1e-10))

    # --- 成交额占比变化 ---
    amt_ratio = amount / (ts_mean(amount, 20) + 1e-10)
    add("amount_ratio_20d", amt_ratio)

    # --- VWAP 偏离 ---
    vwap = amount / (vol + 1e-10)
    add("vwap_deviation", (close - vwap) / (vwap + 1e-10))

    result = torch.stack(factors, dim=2)  # (T, N, K)
    print(f"基准因子池: {len(names)} 个因子")
    for i, n in enumerate(names):
        f = result[:, :, i]
        finite = torch.isfinite(f).float().mean().item()
        print(f"  {i:2d}. {n:30s} finite={finite:.2%}")

    return result, names
