"""
E9 候选池质量：增量搜索反馈是否改变了"能找到什么"。

对每个 (生成器, 窗口, 种子)，两种搜索反馈各得一个候选池（预算对齐）。
各取训练期增量分数前 N 个（N=100）不同信号，计算测试期偏秩增量 IC（按训练方向）。
比较两池：前 N 的测试期增量 IC 均值、前 10 均值、最大值、测试期增量 IC > 0.01 的比例，
以及训练期增量分数 → 测试期增量 IC 的秩相关（排序的样本外可靠性）。
若两池差异很小，说明增量信号在两种搜索下都能产生，关键在于事后的增量排序与准入。

用法: python src/engine/run_e9_pool_quality.py --gen gp|ag
输出: results/e9_pool/{gen}.json
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import spearmanr

from src.engine import analyze_e1 as A
from src.engine.data_loader import load_windows, eval_expr
from src.engine.gp_engine import build_pset, setup_deap
from src.engine.run_e7_selection import load_pool, INPUT_NAMES
from src.evaluation.fast_eval import fast_incremental_ic_series

OUT_DIR = Path("results/e9_pool")
TOP_N = 100


def run_pair(args):
    gen, seed, w = args
    pset = build_pset(INPUT_NAMES); setup_deap(pset)
    raw = load_pool(gen, "raw_ic", seed, w)
    inc = load_pool(gen, "incremental", seed, w)
    if raw is None or inc is None:
        return None
    n = min(len(raw), len(inc))
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    te = data["test"]
    fwd, mask, base = te["fwd"].numpy(), te["mask"].numpy(), te["base"].numpy()
    out = {"gen": gen, "seed": seed, "test_year": w[4][:4], "n_budget": n, "pools": {}}
    cache, bcache = {}, {}
    for name, pool in (("raw_ic", raw[:n]), ("incremental", inc[:n])):
        sent = A.select_distinct(pool, "fit_inc", data, pset, k=TOP_N, cache=cache)
        tr_score, te_inc = [], []
        for c in sent:
            if c.get("inc_mean") is None:
                continue
            fv = eval_expr(c["expr"], te, pset)
            if fv is None:
                continue
            sign = 1.0 if c["inc_mean"] > 0 else -1.0
            ic = np.nanmean(fast_incremental_ic_series(fv * sign, fwd, base, mask, cache=bcache))
            if np.isfinite(ic):
                tr_score.append(c["fit_inc"]); te_inc.append(float(ic))
        te_inc = np.array(te_inc)
        out["pools"][name] = {
            "n": len(te_inc),
            "mean_top100": float(te_inc.mean()) if len(te_inc) else None,
            "mean_top10": float(te_inc[:10].mean()) if len(te_inc) else None,
            "max": float(te_inc.max()) if len(te_inc) else None,
            "frac_gt_001": float((te_inc > 0.01).mean()) if len(te_inc) else None,
            "rank_corr_train_test": float(spearmanr(tr_score, te_inc).correlation) if len(te_inc) > 5 else None,
            "train_fit_inc_top10": float(np.mean(tr_score[:10])) if tr_score else None,
            "te_inc": te_inc.tolist(),
        }
    p = out["pools"]
    print(f"[{gen}] {w[4][:4]} seed={seed} raw-pool top10 {p['raw_ic']['mean_top10']:+.4f} "
          f"inc-pool top10 {p['incremental']['mean_top10']:+.4f}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", choices=["gp", "ag"], required=True)
    ap.add_argument("--workers", type=int, default=21)
    a = ap.parse_args()
    tasks = [(a.gen, s, w) for w in A.WINDOWS for s in A.SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = [r for r in ex.map(run_pair, tasks) if r is not None]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{a.gen}.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs {time.time()-t0:.0f}s", flush=True)
