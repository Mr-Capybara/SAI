"""
因子评估工具集：
- Rank IC / ICIR
- 增量 Rank IC（对基准池正交化后）
- Fama-MacBeth 回归
- Newey-West t 统计量
- 换手率计算
"""

import numpy as np
import pandas as pd
from scipy import stats


# =========================================================================
# 基础 IC
# =========================================================================

def rank_ic_series(factor: pd.DataFrame, forward_ret: pd.DataFrame,
                   mask: pd.DataFrame = None) -> pd.Series:
    """
    逐日计算因子值与未来收益的截面 Rank IC (Spearman)。

    参数：
        factor:      (n_dates, n_stocks) 因子值
        forward_ret: (n_dates, n_stocks) 未来收益
        mask:        (n_dates, n_stocks) bool，True 表示有效

    返回：
        pd.Series, index=日期, value=当日 Rank IC
    """
    if mask is not None:
        factor = factor.where(mask)
        forward_ret = forward_ret.where(mask)

    ic_values = {}
    for date in factor.index:
        f = factor.loc[date].dropna()
        r = forward_ret.loc[date].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 30:
            continue
        corr, _ = stats.spearmanr(f[common], r[common])
        if np.isfinite(corr):
            ic_values[date] = corr

    return pd.Series(ic_values, name="rank_ic")


def ic_summary(ic_series: pd.Series) -> dict:
    """IC 序列的汇总统计。"""
    ic = ic_series.dropna()
    n = len(ic)
    if n == 0:
        return {"mean": np.nan, "std": np.nan, "icir": np.nan,
                "t_stat": np.nan, "pct_positive": np.nan, "n": 0}
    mean = ic.mean()
    std = ic.std(ddof=1)
    icir = mean / std if std > 0 else np.nan
    t = mean / (std / np.sqrt(n)) if std > 0 else np.nan
    return {
        "mean": mean,
        "std": std,
        "icir": icir,
        "t_stat": t,
        "pct_positive": (ic > 0).mean(),
        "n": n,
    }


# =========================================================================
# Newey-West t 统计量
# =========================================================================

def newey_west_t(series: pd.Series, max_lag: int = None) -> float:
    """
    对一个时间序列计算 Newey-West 调整的 t 统计量（检验均值是否为零）。
    max_lag 默认取 floor(4 * (T/100)^(2/9))。
    """
    x = series.dropna().values
    T = len(x)
    if T < 10:
        return np.nan

    if max_lag is None:
        max_lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
        max_lag = max(max_lag, 1)

    xbar = x.mean()
    e = x - xbar

    # Gamma_0
    gamma0 = np.dot(e, e) / T

    # Newey-West 加权
    nw_var = gamma0
    for j in range(1, max_lag + 1):
        w = 1 - j / (max_lag + 1)
        gamma_j = np.dot(e[j:], e[:-j]) / T
        nw_var += 2 * w * gamma_j

    se = np.sqrt(nw_var / T)
    if se < 1e-15:
        return np.nan
    return xbar / se


# =========================================================================
# 增量 IC（对基准池正交化）
# =========================================================================
def incremental_ic_series(
    factor: np.ndarray,
    forward_ret: np.ndarray,
    base_factors: np.ndarray,
    mask: np.ndarray = None,
) -> np.ndarray:
    """
    逐日计算增量 Rank IC：先对基准池做截面正交化，再取残差与未来收益的 Rank IC。

    参数（全部为 numpy 数组，日期在第 0 维，股票在第 1 维）：
        factor:       (T, N)  候选因子值
        forward_ret:  (T, N)  未来收益
        base_factors: (T, N, K)  基准因子池
        mask:         (T, N)  bool，True=有效

    返回：
        (T,) 每日增量 Rank IC，无效日为 NaN
    """
    T, N = factor.shape
    K = base_factors.shape[2]
    ic_out = np.full(T, np.nan)

    for t in range(T):
        if mask is not None:
            valid = mask[t]
        else:
            valid = np.isfinite(factor[t]) & np.isfinite(forward_ret[t])
            for k in range(K):
                valid &= np.isfinite(base_factors[t, :, k])

        idx = np.where(valid)[0]
        if len(idx) < max(30, K + 5):
            continue

        f = factor[t, idx]
        r = forward_ret[t, idx]
        X = base_factors[t, idx, :]  # (n, K)

        # 正交化：f_resid = f - X @ (X^+ @ f)
        # 用 QR 分解
        Q, R_qr = np.linalg.qr(X, mode="reduced")
        proj = Q @ (Q.T @ f)
        f_resid = f - proj

        # Rank IC
        from scipy.stats import spearmanr
        corr, _ = spearmanr(f_resid, r)
        if np.isfinite(corr):
            ic_out[t] = corr

    return ic_out


# =========================================================================
# Fama-MacBeth 回归
# =========================================================================

def fama_macbeth(
    forward_ret: np.ndarray,
    test_factor: np.ndarray,
    base_factors: np.ndarray,
    mask: np.ndarray = None,
) -> dict:
    """
    Fama-MacBeth 回归：逐日做截面回归，取 test_factor 系数的时间序列均值和
    Newey-West t 统计量。

    参数（numpy 数组）：
        forward_ret:  (T, N)
        test_factor:  (T, N)
        base_factors: (T, N, K)
        mask:         (T, N) bool

    返回：
        dict: coef_mean, coef_std, t_nw, n_days
    """
    T, N = forward_ret.shape
    K = base_factors.shape[2]
    coefs = []

    for t in range(T):
        if mask is not None:
            valid = mask[t]
        else:
            valid = np.isfinite(forward_ret[t]) & np.isfinite(test_factor[t])
            for k in range(K):
                valid &= np.isfinite(base_factors[t, :, k])

        idx = np.where(valid)[0]
        if len(idx) < max(30, K + 5):
            continue

        y = forward_ret[t, idx]
        X = np.column_stack([
            base_factors[t, idx, :],
            test_factor[t, idx],
            np.ones(len(idx)),
        ])  # (n, K+2)

        # OLS: beta = (X'X)^{-1} X'y
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            coefs.append(beta[K])  # test_factor 的系数
        except np.linalg.LinAlgError:
            continue

    coefs = np.array(coefs)
    if len(coefs) < 10:
        return {"coef_mean": np.nan, "coef_std": np.nan,
                "t_nw": np.nan, "n_days": len(coefs)}

    coef_series = pd.Series(coefs)
    t_nw = newey_west_t(coef_series)

    return {
        "coef_mean": coefs.mean(),
        "coef_std": coefs.std(ddof=1),
        "t_nw": t_nw,
        "n_days": len(coefs),
    }


# =========================================================================
# 换手率
# =========================================================================

def factor_turnover(factor: np.ndarray, mask: np.ndarray = None) -> np.ndarray:
    """
    因子换手率：每日因子值的截面排名变化。
    定义为 rank_corr(factor_t, factor_{t-1}) 的补数：1 - spearman(f_t, f_{t-1})。
    值越大换手越高。

    参数：
        factor: (T, N) 因子值
        mask:   (T, N) bool

    返回：
        (T,) 每日换手率，第 0 日为 NaN
    """
    T, N = factor.shape
    turnover = np.full(T, np.nan)

    for t in range(1, T):
        if mask is not None:
            valid = mask[t] & mask[t - 1]
        else:
            valid = np.isfinite(factor[t]) & np.isfinite(factor[t - 1])

        idx = np.where(valid)[0]
        if len(idx) < 30:
            continue

        from scipy.stats import spearmanr
        corr, _ = spearmanr(factor[t, idx], factor[t - 1, idx])
        if np.isfinite(corr):
            turnover[t] = 1 - corr

    return turnover
