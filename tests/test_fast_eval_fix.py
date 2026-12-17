"""
fast_eval 修复验证测试。

覆盖:
  1. 常数因子 → IC 应为 NaN（非 0.5723）
  2. 完全随机因子 → IC 均值接近 0
  3. 基准因子的精确复制 → 增量 IC ≈ 0
  4. 已知强信号 → IC 显著
  5. 和 scipy.spearmanr 的一致性
  6. 退化因子（全相同值）→ NaN
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import numpy as np
from scipy.stats import spearmanr, rankdata
from src.evaluation.fast_eval import (
    fast_rank_ic_series, fast_incremental_ic_series,
    fast_turnover, compute_fitness_raw, compute_fitness_incremental,
    _avg_rank, _is_degenerate,
)

np.random.seed(42)
T, N = 200, 800
K = 7

# 生成合成数据
ret = np.random.randn(T, N) * 0.02
mask = np.ones((T, N), dtype=bool)
# 随机掩掉 5%
mask[np.random.rand(T, N) < 0.05] = False

base = np.random.randn(T, N, K)

passed = 0
total = 0


def check(name, condition, detail=""):
    global passed, total
    total += 1
    if condition:
        passed += 1
        print(f"  ✓ {name}")
    else:
        print(f"  ✗ {name}  {detail}")


print("\n=== Test 1: 常数因子 → IC 全部 NaN ===")
const_factor = np.ones((T, N)) * 42.0
ics = fast_rank_ic_series(const_factor, ret, mask)
n_valid = np.sum(np.isfinite(ics))
check("常数因子 IC 全 NaN", n_valid == 0,
      f"got {n_valid} finite values, first={ics[np.isfinite(ics)][:3] if n_valid > 0 else 'none'}")

fit = compute_fitness_raw(const_factor, ret, mask, node_count=1)
check("常数因子 fitness = -999", fit == -999.0, f"got {fit}")


print("\n=== Test 2: 随机因子 → IC 均值接近 0 ===")
rand_factor = np.random.randn(T, N)
ics = fast_rank_ic_series(rand_factor, ret, mask)
valid = ics[np.isfinite(ics)]
check("随机因子 IC 均值 |mean| < 0.05", abs(valid.mean()) < 0.05,
      f"mean={valid.mean():.4f}")
check("随机因子有足够有效天数", len(valid) > 100, f"n={len(valid)}")


print("\n=== Test 3: 和 scipy.spearmanr 一致 ===")
ics_fast = fast_rank_ic_series(rand_factor, ret, mask)
ics_scipy = np.full(T, np.nan)
for t in range(T):
    v = mask[t] & np.isfinite(rand_factor[t]) & np.isfinite(ret[t])
    idx = np.where(v)[0]
    if len(idx) < 30:
        continue
    c, _ = spearmanr(rand_factor[t, idx], ret[t, idx])
    if np.isfinite(c):
        ics_scipy[t] = c

both_valid = np.isfinite(ics_fast) & np.isfinite(ics_scipy)
diff = np.abs(ics_fast[both_valid] - ics_scipy[both_valid])
check("与 scipy 最大偏差 < 1e-10", diff.max() < 1e-10,
      f"max_diff={diff.max():.2e}")


print("\n=== Test 4: 已知信号 → IC 显著 ===")
# ret 和 signal 有 0.3 相关
signal = ret * 0.3 + np.random.randn(T, N) * 0.02 * np.sqrt(1 - 0.3**2)
ics = fast_rank_ic_series(signal, ret, mask)
valid = ics[np.isfinite(ics)]
check("已知信号 IC 均值 > 0.1", valid.mean() > 0.1,
      f"mean={valid.mean():.4f}")


print("\n=== Test 5: 基准精确复制 → 增量 IC ≈ 0 ===")
# 候选 = base[:,0] 的精确复制
copy_factor = base[:, :, 0].copy()
ics = fast_incremental_ic_series(copy_factor, ret, base, mask)
valid = ics[np.isfinite(ics)]
if len(valid) > 0:
    check("精确复制增量 IC |mean| < 0.01", abs(valid.mean()) < 0.01,
          f"mean={valid.mean():.4f}")
    # 大部分日应该被标记为 0（残差方差比太低）
    zero_days = np.sum(valid == 0.0)
    check("精确复制大部分日 IC=0", zero_days > len(valid) * 0.5,
          f"zero_days={zero_days}/{len(valid)}")
else:
    check("精确复制增量 IC 全部无效（也可接受）", True)


print("\n=== Test 6: 基准单调变换 → 增量 IC ≈ 0 ===")
# 候选 = base[:,0]^3（单调变换，秩不变）
mono_factor = base[:, :, 0] ** 3
ics = fast_incremental_ic_series(mono_factor, ret, base, mask)
valid = ics[np.isfinite(ics)]
if len(valid) > 0:
    check("单调变换增量 IC |mean| < 0.01", abs(valid.mean()) < 0.01,
          f"mean={valid.mean():.4f}")
else:
    check("单调变换增量 IC 全部无效（也可接受）", True)


print("\n=== Test 7: 独立强信号 → 增量 IC 显著 ===")
# 一个和 base 独立的信号
indep_signal = ret * 0.3 + np.random.randn(T, N) * 0.02 * 0.95
ics = fast_incremental_ic_series(indep_signal, ret, base, mask)
valid = ics[np.isfinite(ics)]
check("独立信号增量 IC mean > 0.05", valid.mean() > 0.05,
      f"mean={valid.mean():.4f}")
check("独立信号增量 IC 有效天数 > 100", len(valid) > 100,
      f"n={len(valid)}")


print("\n=== Test 8: 常数因子增量 fitness = -999 ===")
fit = compute_fitness_incremental(const_factor, ret, base, mask, node_count=1)
check("常数因子增量 fitness = -999", fit == -999.0, f"got {fit}")


print("\n=== Test 9: 换手率平均秩 ===")
to = fast_turnover(rand_factor, mask)
valid_to = to[np.isfinite(to)]
check("换手率有效天数 > 100", len(valid_to) > 100, f"n={len(valid_to)}")
check("换手率范围 [0, 2]", valid_to.min() >= -0.01 and valid_to.max() <= 2.01,
      f"min={valid_to.min():.3f} max={valid_to.max():.3f}")

# 常数因子换手率
to_const = fast_turnover(const_factor, mask)
n_valid_to = np.sum(np.isfinite(to_const))
check("常数因子换手率全 NaN", n_valid_to == 0, f"got {n_valid_to} finite")


print("\n=== Test 10: 置换不变性 ===")
# 同时置换股票列，IC 不变
perm = np.random.permutation(N)
factor_perm = rand_factor[:, perm]
ret_perm = ret[:, perm]
mask_perm = mask[:, perm]
ics_orig = fast_rank_ic_series(rand_factor, ret, mask)
ics_perm = fast_rank_ic_series(factor_perm, ret_perm, mask_perm)
both = np.isfinite(ics_orig) & np.isfinite(ics_perm)
diff = np.abs(ics_orig[both] - ics_perm[both])
check("置换不变性：max diff < 1e-10", diff.max() < 1e-10,
      f"max_diff={diff.max():.2e}")


print(f"\n{'='*50}")
print(f"结果: {passed}/{total} 通过")
if passed < total:
    print("有测试失败！")
    sys.exit(1)
else:
    print("全部通过 ✓")

