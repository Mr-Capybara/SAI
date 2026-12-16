"""
GPU 加速的因子算子库。

所有算子接收和返回 (T, N) 的 torch.Tensor，T=交易日数，N=股票数。
时序算子沿 dim=0 滑动，截面算子沿 dim=1 操作。
"""

import torch
import numpy as np

DEVICE = "cpu"  # 由外部设置


def set_device(dev: str):
    global DEVICE
    DEVICE = dev


# =========================================================================
# 数学算子（逐元素）
# =========================================================================

def op_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b


def op_sub(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a - b


def op_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a * b


def op_div(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """安全除法，分母为零时返回 NaN。"""
    return torch.where(b.abs() > 1e-10, a / b, torch.tensor(float("nan"), device=a.device))


def op_abs(a: torch.Tensor) -> torch.Tensor:
    return a.abs()


def op_log(a: torch.Tensor) -> torch.Tensor:
    """安全 log，非正数返回 NaN。"""
    return torch.where(a > 1e-10, torch.log(a), torch.tensor(float("nan"), device=a.device))


def op_sign(a: torch.Tensor) -> torch.Tensor:
    return torch.sign(a)


def op_neg(a: torch.Tensor) -> torch.Tensor:
    return -a


# =========================================================================
# 时序算子（沿 dim=0 滑动窗口）
# =========================================================================
def _rolling_window(x: torch.Tensor, window: int) -> torch.Tensor:
    """
    构造滑动窗口视图：(T, N) -> (T - window + 1, window, N)。
    前 window-1 行没有完整窗口，后续用 NaN 填充。
    """
    T, N = x.shape
    if T < window:
        return x.unsqueeze(1)  # fallback
    # unfold 在 dim=0 上展开
    return x.unfold(0, window, 1)  # (T - window + 1, N, window)


def ts_mean(x: torch.Tensor, window: int) -> torch.Tensor:
    """时序均值。"""
    T, N = x.shape
    out = torch.full_like(x, float("nan"))
    if T < window:
        return out
    rolled = _rolling_window(x, window)  # (T-w+1, N, w)
    out[window - 1:] = rolled.nanmean(dim=2)
    return out


def ts_std(x: torch.Tensor, window: int) -> torch.Tensor:
    """时序标准差（无偏）。"""
    T, N = x.shape
    out = torch.full_like(x, float("nan"))
    if T < window or window < 2:
        return out
    rolled = _rolling_window(x, window)  # (T-w+1, N, w)
    # nanstd 不直接支持，手动算
    m = rolled.nanmean(dim=2, keepdim=True)
    diff = rolled - m
    diff = torch.where(torch.isnan(rolled), torch.zeros_like(diff), diff)
    count = (~torch.isnan(rolled)).float().sum(dim=2)
    var = (diff ** 2).nansum(dim=2) / (count - 1).clamp(min=1)
    out[window - 1:] = var.sqrt()
    return out


def ts_delta(x: torch.Tensor, window: int) -> torch.Tensor:
    """x_t - x_{t-window}。"""
    T, N = x.shape
    out = torch.full_like(x, float("nan"))
    if T <= window:
        return out
    out[window:] = x[window:] - x[:-window]
    return out


def ts_delay(x: torch.Tensor, window: int) -> torch.Tensor:
    """x_{t-window}，即 lag。"""
    T, N = x.shape
    out = torch.full_like(x, float("nan"))
    if T <= window:
        return out
    out[window:] = x[:-window]
    return out


def ts_rank(x: torch.Tensor, window: int) -> torch.Tensor:
    """
    时序排名百分比：x_t 在过去 window 天中的分位数。
    """
    T, N = x.shape
    out = torch.full_like(x, float("nan"))
    if T < window:
        return out
    rolled = _rolling_window(x, window)  # (T-w+1, N, w)
    # 当前值是最后一个元素
    current = rolled[:, :, -1:]  # (T-w+1, N, 1)
    rank_pct = (rolled < current).float().nanmean(dim=2)
    out[window - 1:] = rank_pct
    return out


def ts_max(x: torch.Tensor, window: int) -> torch.Tensor:
    """时序最大值。"""
    T, N = x.shape
    out = torch.full_like(x, float("nan"))
    if T < window:
        return out
    rolled = _rolling_window(x, window)
    vals = torch.where(torch.isnan(rolled), torch.tensor(float("-inf"), device=x.device), rolled)
    out[window - 1:] = vals.max(dim=2).values
    return out


def ts_min(x: torch.Tensor, window: int) -> torch.Tensor:
    """时序最小值。"""
    T, N = x.shape
    out = torch.full_like(x, float("nan"))
    if T < window:
        return out
    rolled = _rolling_window(x, window)
    vals = torch.where(torch.isnan(rolled), torch.tensor(float("inf"), device=x.device), rolled)
    out[window - 1:] = vals.min(dim=2).values
    return out


def ts_corr(x: torch.Tensor, y: torch.Tensor, window: int) -> torch.Tensor:
    """时序相关系数 corr(x, y) over rolling window。"""
    T, N = x.shape
    out = torch.full_like(x, float("nan"))
    if T < window or window < 3:
        return out
    rx = _rolling_window(x, window)  # (T-w+1, N, w)
    ry = _rolling_window(y, window)

    mx = rx.nanmean(dim=2, keepdim=True)
    my = ry.nanmean(dim=2, keepdim=True)
    dx = rx - mx
    dy = ry - my
    # 把 NaN 位置置零
    nan_mask = torch.isnan(rx) | torch.isnan(ry)
    dx = torch.where(nan_mask, torch.zeros_like(dx), dx)
    dy = torch.where(nan_mask, torch.zeros_like(dy), dy)

    cov = (dx * dy).sum(dim=2)
    sx = (dx ** 2).sum(dim=2).sqrt()
    sy = (dy ** 2).sum(dim=2).sqrt()
    denom = sx * sy
    corr = torch.where(denom > 1e-10, cov / denom,
                        torch.tensor(float("nan"), device=x.device))
    out[window - 1:] = corr
    return out


# =========================================================================
# 截面算子（沿 dim=1 操作，每天独立）
# =========================================================================

def cs_rank(x: torch.Tensor) -> torch.Tensor:
    """截面排名百分比，NaN 保持为 NaN。"""
    out = torch.full_like(x, float("nan"))
    for t in range(x.shape[0]):
        row = x[t]
        valid = ~torch.isnan(row)
        if valid.sum() < 2:
            continue
        vals = row[valid]
        ranks = vals.argsort().argsort().float()
        ranks = ranks / (ranks.max().clamp(min=1))
        out[t, valid] = ranks
    return out


def cs_zscore(x: torch.Tensor) -> torch.Tensor:
    """截面 z-score 标准化。"""
    out = torch.full_like(x, float("nan"))
    for t in range(x.shape[0]):
        row = x[t]
        valid = ~torch.isnan(row)
        if valid.sum() < 5:
            continue
        vals = row[valid]
        m = vals.mean()
        s = vals.std()
        if s > 1e-10:
            out[t, valid] = (vals - m) / s
    return out


def cs_scale(x: torch.Tensor) -> torch.Tensor:
    """截面缩放，使绝对值之和为 1。"""
    out = torch.full_like(x, float("nan"))
    for t in range(x.shape[0]):
        row = x[t]
        valid = ~torch.isnan(row)
        if valid.sum() < 2:
            continue
        vals = row[valid]
        s = vals.abs().sum()
        if s > 1e-10:
            out[t, valid] = vals / s
    return out
