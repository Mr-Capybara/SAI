"""
E2b 半合成检验（修正版）。

设计要点：
  - 存量因子在"送入模型的空间"里表示：截面平均秩再标准化，且逐日正交化；
  - 合成收益 = 存量因子的线性组合 + 噪声 + 已知新信号（强度逐级）；
  - 候选类型：精确复制、单调变换、线性组合、近似复制、纯噪声、已知新信号；
  - 准入规则与 E1 一致：验证期偏秩 IC 的 NW t > 3 且与裸 IC 方向一致。

输出：各类型误收率、检出率-强度曲线。结果存 results/e2b_synth.json。
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.evaluation.fast_eval import fast_incremental_ic_series, fast_rank_ic_series
from src.evaluation import newey_west_t

rng = np.random.default_rng(2026)

T, N, K = 500, 800, 7      # 天数、股票数、存量因子数
REPS = 20                  # 每类候选重复次数
STRENGTHS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
NOISE = 1.0                # 收益噪声


def rank_std(x):
    r = rankdata(x, axis=1)
    return (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-12)


def make_orthogonal(rs):
    """逐日对 K 列做 Gram-Schmidt 正交化（在 rank 标准化之后）。"""
    T_, N_, K_ = rs.shape
    out = np.empty_like(rs)
    for t in range(T_):
        Q, _ = np.linalg.qr(rs[t])          # N x K 正交列
        Q = Q * np.sqrt(N_)                  # 缩放让 std ~ 1
        out[t] = Q
    return out


# ---- 1. 存量因子：秩标准化 + 逐日正交 ----
base_raw = rng.standard_normal((T, N, K))
R0 = np.stack([rank_std(base_raw[:, :, k]) for k in range(K)], axis=2)
B = make_orthogonal(R0)                       # 正交秩标准化存量因子

# ---- 2. 合成收益 ----
beta = np.array([0.30, -0.20, 0.15, -0.10, 0.05, 0.0, 0.0])
y_sig = np.einsum('tnk,k->tn', B, beta)
# 已知新信号：与存量因子独立
g = rng.standard_normal((T, N))
mask = np.ones((T, N), dtype=bool)

y_by_s = {s: y_sig + NOISE * rng.standard_normal((T, N)) + s * g for s in STRENGTHS}
y0 = y_by_s[0.0]


def admit(f, y, base):
    """准入：偏秩 IC 的 NW t > 3，且与裸 IC 方向一致。"""
    ic = fast_incremental_ic_series(f, y, base, mask)
    v = ic[np.isfinite(ic)]
    if len(v) < 20 or v.std() < 1e-12:
        return False, 0.0, 0.0
    t = newey_west_t(pd.Series(v), max_lag=5)
    raw = fast_rank_ic_series(f, y, mask)
    rv = raw[np.isfinite(raw)]
    raw_mean = float(rv.mean()) if len(rv) else 0.0
    ok = (np.isfinite(t) and abs(t) > 3.0 and np.sign(v.mean()) == np.sign(raw_mean))
    return bool(ok), float(t), float(v.mean())


res = []

# ---- 3. 候选 ----
# (a) 精确复制 / 单调变换
for k in range(K):
    res.append({"type": "exact_copy", **dict(zip(("passed", "t", "inc"), admit(B[:, :, k], y0, B)))})
    res.append({"type": "monotone", **dict(zip(("passed", "t", "inc"), admit(np.exp(B[:, :, k] * 0.5), y0, B)))})

# (b) 线性组合（在模型空间：秩标准化的存量因子的线性组合）
for _ in range(REPS):
    w = rng.standard_normal(K); w /= np.linalg.norm(w)
    f = np.einsum('tnk,k->tn', B, w)
    res.append({"type": "linear_combo", **dict(zip(("passed", "t", "inc"), admit(f, y0, B)))})

# (c) 近似复制
for eps in (0.01, 0.05, 0.1):
    for _ in range(REPS):
        k = rng.integers(K)
        f = B[:, :, k] + eps * rng.standard_normal((T, N))
        res.append({"type": f"near_copy_{eps}", **dict(zip(("passed", "t", "inc"), admit(f, y0, B)))})

# (d) 纯噪声
for _ in range(REPS):
    f = rng.standard_normal((T, N))
    res.append({"type": "noise", **dict(zip(("passed", "t", "inc"), admit(f, y0, B)))})

# (e) 已知新信号：强度逐级
for s in STRENGTHS:
    for _ in range(REPS):
        res.append({"type": f"signal_{s}", **dict(zip(("passed", "t", "inc"), admit(g, y_by_s[s], B)))})

df = pd.DataFrame(res)
out = {
    "summary": df.groupby("type").agg(n=("passed", "count"), admitted=("passed", "sum"),
                                     rate=("passed", "mean")).round(4).to_dict("index"),
    "by_type": df.to_dict("records"),
}
with open("/home/yinzehua/project/SAI/results/e2b_synth.json", "w") as f:
    json.dump(out, f, indent=2, default=float)

print("\n=== E2b 半合成检验（修正版） ===")
for tname, g_ in df.groupby("type"):
    print(f"{tname:16s} n={len(g_):3d} admitted={int(g_['passed'].sum()):3d} rate={g_['passed'].mean():.0%} mean|t|={g_['t'].abs().mean():7.1f}")
