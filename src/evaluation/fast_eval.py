"""
向量化的适应度函数，替代逐日 scipy.spearmanr 的慢速实现。
支持裸 IC 和增量 IC（偏秩相关）两种模式。

修复记录 (2026-12-17):
  - argsort().argsort() → 平均秩 (scipy.stats.rankdata)
  - QR 投影缺截距 → 加入截距列
  - 无退化检查 → 检查截面标准差和残差方差比
  - 增量 IC 改为偏秩相关 (partial rank correlation)
"""
import numpy as np
from scipy.stats import rankdata


# =====================================================================
# 辅助：平均秩
# =====================================================================

def _avg_rank(x: np.ndarray) -> np.ndarray:
    """返回平均秩（从 0 开始，使 Pearson(rank, rank) == Spearman）。"""
    return rankdata(x, method="average") - 1.0


def _is_degenerate(x: np.ndarray, eps: float = 1e-8) -> bool:
    """截面标准差 < eps 视为退化（近常数）。"""
    return x.std(ddof=0) < eps


# =====================================================================
# Rank IC（裸）
# =====================================================================

def fast_rank_ic_series(factor: np.ndarray, ret: np.ndarray,
                        mask: np.ndarray) -> np.ndarray:
    """
    逐日截面 Rank IC（Spearman 相关）。
    factor/ret/mask: (T, N) numpy arrays。
    返回 (T,) IC 序列，退化日为 NaN。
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

        # 退化检查
        if _is_degenerate(f) or _is_degenerate(r):
            continue

        f_rank = _avg_rank(f)
        r_rank = _avg_rank(r)
        f_rank -= f_rank.mean()
        r_rank -= r_rank.mean()
        denom = np.sqrt((f_rank ** 2).sum() * (r_rank ** 2).sum())
        if denom > 0:
            ics[t] = (f_rank * r_rank).sum() / denom
    return ics


# =====================================================================
# 增量 IC（偏秩相关 / partial rank correlation）
# =====================================================================

def _base_basis(base_factors, t, idx, K, cache):
    """
    返回 Z=[1, R(base)] 在有效股票 idx 上的正交基 U_eff。
    cache 为 dict 时按 (t, idx 的哈希) 缓存：同一天候选的有效股票集合多数相同，
    基准投影只需算一次。
    """
    key = None
    if cache is not None:
        key = (t, hash(idx.tobytes()))
        hit = cache.get(key)
        if hit is not None:
            return hit
    n = len(idx)
    base_ranks = np.column_stack([
        _avg_rank(base_factors[t, idx, k].astype(np.float64)) for k in range(K)
    ])
    Z = np.column_stack([np.ones(n), base_ranks])
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    tol = s[0] * 1e-10 if s[0] > 0 else 1e-10
    U_eff = U[:, :int(np.sum(s > tol))]
    if cache is not None:
        if len(cache) > 20000:   # 防止内存无限增长
            cache.clear()
        cache[key] = U_eff
    return U_eff


def fast_incremental_ic_series(factor: np.ndarray, ret: np.ndarray,
                               base_factors: np.ndarray,
                               mask: np.ndarray,
                               min_resid_var_ratio: float = 1e-6,
                               cache: dict = None,
                               ) -> np.ndarray:
    """
    逐日偏秩相关 (partial rank IC)。

    步骤：
      1. 对候选和收益分别取截面平均秩
      2. 构造控制矩阵 Z = [1, R(base_1), ..., R(base_K)]
      3. 对 Z 做 SVD 截断（丢弃近零奇异值列）
      4. 计算 M_Z R(f) 和 M_Z R(y) 的 Pearson 相关

    参数:
        factor:       (T, N)
        ret:          (T, N)
        base_factors: (T, N, K)
        mask:         (T, N) bool
        min_resid_var_ratio: 残差方差占比低于此值的日标记为 NaN

    返回: (T,) 偏秩 IC 序列
    """
    T, N = factor.shape
    K = base_factors.shape[2]
    ics = np.full(T, np.nan)

    for t in range(T):
        valid = mask[t] & np.isfinite(factor[t]) & np.isfinite(ret[t])
        for k in range(K):
            valid &= np.isfinite(base_factors[t, :, k])
        idx = np.where(valid)[0]
        # 至少需要 K+2 个自由度（截距 + K 个基准 + 候选）
        if len(idx) < max(30, K + 5):
            continue

        f = factor[t, idx].astype(np.float64)
        r = ret[t, idx].astype(np.float64)

        # 退化检查
        if _is_degenerate(f) or _is_degenerate(r):
            continue

        # 1. 取截面平均秩
        f_rank = _avg_rank(f)
        r_rank = _avg_rank(r)

        # 2-3. 控制矩阵 Z = [1, R(base)] 的正交基（只依赖基准、收益和掩码，可缓存）
        U_eff = _base_basis(base_factors, t, idx, K, cache)

        # M_Z x = x - U_eff @ (U_eff' @ x)
        f_resid = f_rank - U_eff @ (U_eff.T @ f_rank)
        r_resid = r_rank - U_eff @ (U_eff.T @ r_rank)

        # 4. 残差方差比检查
        f_var_total = np.var(f_rank, ddof=0)
        f_var_resid = np.var(f_resid, ddof=0)
        if f_var_total < 1e-15 or f_var_resid / f_var_total < min_resid_var_ratio:
            # 候选几乎完全被基准解释，无增量信息
            ics[t] = 0.0
            continue

        # 5. Pearson(残差, 残差) = 偏秩相关
        f_resid -= f_resid.mean()
        r_resid -= r_resid.mean()
        denom = np.sqrt((f_resid ** 2).sum() * (r_resid ** 2).sum())
        if denom > 0:
            ics[t] = (f_resid * r_resid).sum() / denom

    return ics


# =====================================================================
# 换手率
# =====================================================================

def fast_turnover(factor: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """因子换手率：1 - rank_corr(f_t, f_{t-1})，使用平均秩。"""
    T, N = factor.shape
    turnover = np.full(T, np.nan)
    for t in range(1, T):
        valid = (mask[t] & mask[t - 1]
                 & np.isfinite(factor[t]) & np.isfinite(factor[t - 1]))
        idx = np.where(valid)[0]
        if len(idx) < 30:
            continue
        f0 = factor[t - 1, idx].astype(np.float64)
        f1 = factor[t, idx].astype(np.float64)
        if _is_degenerate(f0) or _is_degenerate(f1):
            continue
        r0 = _avg_rank(f0)
        r1 = _avg_rank(f1)
        r0 -= r0.mean()
        r1 -= r1.mean()
        denom = np.sqrt((r0 ** 2).sum() * (r1 ** 2).sum())
        if denom > 0:
            turnover[t] = 1.0 - (r0 * r1).sum() / denom
    return turnover


# =====================================================================
# 适应度函数
# =====================================================================

def compute_fitness_raw(factor_np, fwd_np, mask_np, node_count,
                        parsimony=0.005):
    """裸 IC 适应度 = |ICIR| - parsimony * nodes（取绝对值，方向在验证时确定）。"""
    ics = fast_rank_ic_series(factor_np, fwd_np, mask_np)
    valid = ics[np.isfinite(ics)]
    if len(valid) < 20:
        return -999.0
    mean, std = valid.mean(), valid.std(ddof=1)
    if std < 1e-10:
        return -999.0
    return abs(mean / std) - parsimony * node_count


def compute_fitness_incremental(factor_np, fwd_np, base_np, mask_np,
                                node_count, turnover_penalty=0.1,
                                parsimony=0.005, cache=None):
    """增量适应度 = |inc_ICIR| - turnover * mean_to - parsimony * nodes。"""
    ics = fast_incremental_ic_series(factor_np, fwd_np, base_np, mask_np,
                                     cache=cache)
    valid = ics[np.isfinite(ics)]
    if len(valid) < 20:
        return -999.0
    mean, std = valid.mean(), valid.std(ddof=1)
    if std < 1e-10:
        return -999.0
    icir = abs(mean / std)

    to = fast_turnover(factor_np, mask_np)
    valid_to = to[np.isfinite(to)]
    mean_to = valid_to.mean() if len(valid_to) > 0 else 0

    return icir - turnover_penalty * mean_to - parsimony * node_count
