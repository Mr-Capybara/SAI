"""
E11 下游模型稳健性：把主终点的滚动岭回归换成 LightGBM，检验结论是否依赖线性模型。

复用四格（GP 与 AlphaGen）已入选的因子，不重新选择。设置与岭回归一致：
  滚动窗口 250 日、标签滞后 6 日、每 20 日重拟合、只用到期标签；B 与 B+S 在同一评估集上比较。
LightGBM：回归目标为截面秩标准化后的 5 日收益，num_leaves=15, 100 棵树, lr=0.05,
  min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.7（每次拟合下采样至多 20 万样本）。

用法: python src/engine/run_e11_lgbm.py --gen gp|ag
输出: results/e11_lgbm/{gen}.json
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
import lightgbm as lgb
from scipy.stats import rankdata

from src.engine import analyze_e1 as A
from src.engine.data_loader import load_windows, eval_expr
from src.engine.gp_engine import build_pset, setup_deap
from src.engine.run_e7_selection import INPUT_NAMES

OUT_DIR = Path("results/e11_lgbm")
FOUR_GRID = {"gp": Path("results/e1_v2/four_grid.json"),
             "ag": Path("results/e6_alphagen/four_grid.json")}
PARAMS = dict(objective="regression", num_leaves=15, learning_rate=0.05, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=1, seed=0)
N_TREES = 100
MAX_FIT = 200_000


def cs_rank_target(fwd, mask):
    y = np.full(fwd.shape, np.nan)
    for t in range(fwd.shape[0]):
        v = mask[t] & np.isfinite(fwd[t])
        if v.sum() > 10:
            r = rankdata(fwd[t, v]); y[t, v] = (r - r.mean()) / r.std()
    return y


def lgb_rankic(feats, fwd, mask, n_hist, eval_mask):
    T, N, P = feats.shape
    y_all = cs_rank_target(fwd, mask)
    rng = np.random.default_rng(0)
    out = np.full(T - n_hist, np.nan)
    model = None
    for t in range(n_hist, T):
        if model is None or (t - n_hist) % A.REFIT_EVERY == 0:
            lo, hi = max(0, t - A.LABEL_LAG - A.FIT_WINDOW), t - A.LABEL_LAG
            X = feats[lo:hi].reshape(-1, P); y = y_all[lo:hi].reshape(-1)
            v = np.where(mask[lo:hi].reshape(-1) & np.isfinite(y) & np.all(np.isfinite(X), axis=1))[0]
            if len(v) > 1000:
                if len(v) > MAX_FIT:
                    v = rng.choice(v, MAX_FIT, replace=False)
                model = lgb.train(PARAMS, lgb.Dataset(X[v], y[v]), num_boost_round=N_TREES)
        if model is None:
            continue
        v = eval_mask[t]
        if v.sum() < 30:
            continue
        pred = model.predict(feats[t, v])
        if pred.std() < 1e-12:
            continue
        out[t - n_hist] = np.corrcoef(rankdata(pred), rankdata(fwd[t, v]))[0, 1]
    return out


def run_pair(args):
    gen, r = args
    pset = build_pset(INPUT_NAMES); setup_deap(pset)
    w = [w for w in A.WINDOWS if w[4][:4] == r["test_year"]][0]
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    va, te = data["val"], data["test"]
    fwd, mask, base = A.stack_periods(va, te)
    univ = np.concatenate([va["tradable"].numpy(), te["tradable"].numpy()])
    base_rs = A.rank_std(base, univ)
    n_hist = len(va["dates"])
    base_mask = mask & np.isfinite(fwd) & np.all(np.isfinite(base_rs), axis=2)
    out = {"gen": gen, "seed": r["seed"], "test_year": r["test_year"], "cells": {}}
    b_cache = {}
    for cell, c in r["cells"].items():
        signs = {g["expr"]: g["sign"] for g in c["gate"] if g["admitted"]}
        new = []
        for e in c["exprs"]:
            fv_val = eval_expr(e, va, pset); fv_te = eval_expr(e, te, pset)
            if fv_val is None or fv_te is None:
                continue
            x = A.rank_std(np.concatenate([fv_val, fv_te]), univ) * signs.get(e, 1.0)
            if np.isfinite(x[mask]).mean() >= A.MIN_FEAT_COVERAGE:
                new.append(x)
        if not new:
            out["cells"][cell] = {"n": 0, "D_lgb": 0.0, "D_ridge": c["D_mean"]}
            continue
        feats = np.concatenate([base_rs, np.stack(new, axis=2)], axis=2)
        common = base_mask & np.all(np.isfinite(feats), axis=2)
        key = common.tobytes().__hash__()
        if key not in b_cache:
            b_cache[key] = lgb_rankic(base_rs, fwd, mask, n_hist, common)
        ib = b_cache[key]
        ibs = lgb_rankic(feats, fwd, mask, n_hist, common)
        out["cells"][cell] = {"n": len(new), "D_lgb": float(np.nanmean(ibs - ib)),
                              "ic_B_lgb": float(np.nanmean(ib)), "D_ridge": c["D_mean"]}
    print(f"[{gen}] {r['test_year']} seed={r['seed']} " + " ".join(
        f"{k[:5]}:{v['D_lgb']*1e4:+.0f}" for k, v in out["cells"].items()), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", choices=["gp", "ag"], required=True)
    ap.add_argument("--workers", type=int, default=21)
    a = ap.parse_args()
    R = json.load(open(FOUR_GRID[a.gen]))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = [x for x in ex.map(run_pair, [(a.gen, r) for r in R]) if x is not None]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{a.gen}.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs {time.time()-t0:.0f}s", flush=True)
