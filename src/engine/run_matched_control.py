"""
同数对照：固定候选池与入选数量，比较不同选择规则选出的因子的测试期表现。

每个 (窗口, 种子, 格) 的送审候选（10 个不同信号）上比较：
  admitted : 增量准入通过（去重后）
  top1/2/3 : 按训练分数顺序的前 k 个准入因子
  rand_k   : 从送审候选中随机取与 admitted 同数量（3 次重复）
  all_sent : 送审全部信号（去重）
终点：D_t（组合预测增量，共同评估集）与 因子级测试期增量 IC。
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json, random, warnings, time
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from deap import gp as deap_gp
from src.engine import analyze_e1 as A
from src.engine.data_loader import load_windows, eval_on
from src.engine.gp_engine import build_pset, setup_deap
from src.evaluation.fast_eval import fast_incremental_ic_series

INPUT_NAMES = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]


def _dedup(xs, data):
    keep, univ = [], data["val"]["tradable"].numpy()
    for c in xs:
        rs = A.rank_std(c["_val"], univ)
        dup = False
        for k in keep:
            v = np.isfinite(rs) & np.isfinite(k["_rs"])
            if v.sum() > 1000 and abs(np.corrcoef(rs[v], k["_rs"][v])[0, 1]) > 0.9:
                dup = True
                break
        if not dup:
            c["_rs"] = rs
            keep.append(c)
    return keep


def run_pair(r, pset):
    w = [w for w in A.WINDOWS if w[4][:4] == r["test_year"]][0]
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    te = data["test"]
    fwd_te, mask_te, base_te = te["fwd"].numpy(), te["mask"].numpy(), te["base"].numpy()

    out = {"seed": r["seed"], "test_year": r["test_year"], "cells": {}}
    for cell, cellv in r["cells"].items():
        cands = []
        for g in cellv["gate"]:
            fn = deap_gp.compile(deap_gp.PrimitiveTree.from_string(g["expr"], pset), pset)
            fv_val = eval_on(fn, data["val"])
            fv_test = eval_on(fn, te)
            if fv_val is None or fv_test is None:
                continue
            sgn = float(g["sign"])
            c = dict(g)
            c["_val"] = fv_val * sgn
            c["_test"] = fv_test * sgn
            cands.append(c)

        admitted = _dedup([c for c in cands if c["admitted"]], data)
        n_adm = len(admitted)

        variants = {"admitted": admitted}
        for kk in (1, 2, 3):
            variants[f"top{kk}"] = admitted[:kk]
        rng = random.Random(r["seed"] * 100 + hash(cell) % 97)
        for i in range(3):
            pick = rng.sample(cands, min(n_adm, len(cands))) if n_adm > 0 else []
            variants[f"rand{i}"] = _dedup(pick, data)
        variants["all_sent"] = _dedup(cands, data)

        cell_out = {}
        for vname, sel in variants.items():
            if not sel:
                cell_out[vname] = {"n": 0, "D": 0.0}
                continue
            b, bs = A.downstream(data, sel)
            d = bs - b
            # 因子级测试期增量 IC
            tin = []
            for s in sel:
                ic = fast_incremental_ic_series(s["_test"], fwd_te, base_te, mask_te)
                v = ic[np.isfinite(ic)]
                if len(v) > 20:
                    tin.append(float(v.mean()))
            cell_out[vname] = {"n": len(sel), "D": float(np.nanmean(d)),
                               "inc": float(np.mean(tin)) if tin else None}
        out["cells"][cell] = cell_out
    return out


def work(args):
    idx = args
    R = json.load(open("results/e1_v2/four_grid.json"))
    pset = build_pset(INPUT_NAMES)
    setup_deap(pset)
    return run_pair(R[idx], pset)


if __name__ == "__main__":
    R = json.load(open("results/e1_v2/four_grid.json"))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(work, range(len(R))))
    with open("results/e1_v2/matched_control.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs, {time.time()-t0:.0f}s", flush=True)
