"""
向量化的适应度函数，替代逐日 scipy.spearmanr 的慢速实现。
支持裸 IC 和增量 IC 两种模式。
"""
import numpy as np


def fast_rank_ic_series(factor: np.ndarray, ret: np.ndarray,
                        mask: np.ndarray) -> np.ndarray:
    """
    向量化 Rank IC 计算。
    factor/ret/mask: (T, N) numpy arrays。
    返回 (T,) IC 序列。
    """
    T, N = factor.shape
    ics = np.full(T, np.nan)
    for t in range(T):
        valid = mask[t] & np.isfinite(factor[t]) & np.isfinite(ret[t])
        idx = np.where(valid)[0]
        if len(idx) < 30:
            continue
        f = factor[t, idx].astype(np.float64)
        r = ret[t, idx].astype(np.float64)
        f_rank = np.empty_like(f)
        f_rank[f.argsort()] = np.arange(len(f), dtype=np.float64)
        r_rank = np.empty_like(r)
        r_rank[r.argsort()] = np.arange(len(r), dtype=np.float64)
        f_rank -= f_rank.mean()
        r_rank -= r_rank.mean()
        denom = np.sqrt((f_rank ** 2).sum() * (r_rank ** 2).sum())
        if denom > 0:
            ics[t] = (f_rank * r_rank).sum() / denom
    return ics


def fast_incremental_ic_series(factor: np.ndarray, ret: np.ndarray,
                               base_factors: np.ndarray,
                               mask: np.ndarray) -> np.ndarray:
    """
    向量化增量 Rank IC：先对基准池 QR 正交化，再算残差的 Rank IC。
    factor: (T, N), ret: (T, N), base_factors: (T, N, K), mask: (T, N) bool
    返回 (T,) 增量 IC 序列。
    """
    T, N = factor.shape
    K = base_factors.shape[2]
    ics = np.full(T, np.nan)

    for t in range(T):
        valid = mask[t] & np.isfinite(factor[t]) & np.isfinite(ret[t])
        for k in range(K):
            valid &= np.isfinite(base_factors[t, :, k])
        idx = np.where(valid)[0]
        if len(idx) < max(30, K + 5):
            continue

        f = factor[t, idx].astype(np.float64)
        r = ret[t, idx].astype(np.float64)
        X = base_factors[t, idx, :].astype(np.float64)

        # QR 正交化
        Q, _ = np.linalg.qr(X, mode="reduced")
        f_resid = f - Q @ (Q.T @ f)

        # Rank IC of residual vs return
        f_rank = np.empty_like(f_resid)
        f_rank[f_resid.argsort()] = np.arange(len(f_resid), dtype=np.float64)
        r_rank = np.empty_like(r)
        r_rank[r.argsort()] = np.arange(len(r), dtype=np.float64)
        f_rank -= f_rank.mean()
        r_rank -= r_rank.mean()
        denom = np.sqrt((f_rank ** 2).sum() * (r_rank ** 2).sum())
        if denom > 0:
            ics[t] = (f_rank * r_rank).sum() / denom

    return ics


def fast_turnover(factor: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """因子换手率：1 - rank_corr(f_t, f_{t-1})。"""
    T, N = factor.shape
    turnover = np.full(T, np.nan)
    for t in range(1, T):
        valid = mask[t] & mask[t - 1] & np.isfinite(factor[t]) & np.isfinite(factor[t - 1])
        idx = np.where(valid)[0]
        if len(idx) < 30:
            continue
        f0 = factor[t - 1, idx].astype(np.float64)
        f1 = factor[t, idx].astype(np.float64)
        r0 = np.empty_like(f0); r0[f0.argsort()] = np.arange(len(f0), dtype=np.float64)
        r1 = np.empty_like(f1); r1[f1.argsort()] = np.arange(len(f1), dtype=np.float64)
        r0 -= r0.mean(); r1 -= r1.mean()
        denom = np.sqrt((r0 ** 2).sum() * (r1 ** 2).sum())
        if denom > 0:
            turnover[t] = 1.0 - (r0 * r1).sum() / denom
    return turnover


def compute_fitness_raw(factor_np, fwd_np, mask_np, node_count,
                        parsimony=0.005):
    """裸 IC 适应度 = ICIR - parsimony * nodes。"""
    ics = fast_rank_ic_series(factor_np, fwd_np, mask_np)
    valid = ics[np.isfinite(ics)]
    if len(valid) < 20:
        return -999.0
    mean, std = valid.mean(), valid.std(ddof=1)
    if std < 1e-10:
        return -999.0
    return mean / std - parsimony * node_count


def compute_fitness_incremental(factor_np, fwd_np, base_np, mask_np,
                                node_count, turnover_penalty=0.1,
                                parsimony=0.005):
    """增量适应度 = inc_ICIR - turnover_penalty * mean_to - parsimony * nodes。"""
    ics = fast_incremental_ic_series(factor_np, fwd_np, base_np, mask_np)
    valid = ics[np.isfinite(ics)]
    if len(valid) < 20:
        return -999.0
    mean, std = valid.mean(), valid.std(ddof=1)
    if std < 1e-10:
        return -999.0
    icir = mean / std

    to = fast_turnover(factor_np, mask_np)
    valid_to = to[np.isfinite(to)]
    mean_to = valid_to.mean() if len(valid_to) > 0 else 0

    return icir - turnover_penalty * mean_to - parsimony * node_count
