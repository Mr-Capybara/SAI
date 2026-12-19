"""
E1 附加对照：同一批送审候选，分别用三种准入规则进入下游评价。
  none      : 不设准入，送审候选全部入模（去重后）
  raw_gate  : 传统准入——验证期裸 IC 的 NW t>3，方向一致，换手上限
  inc_gate  : 本研究准入——验证期 FM 回归（控制存量因子）NW t>3，方向一致，换手上限
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json, time, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from deap import gp as deap_gp

from src.engine import analyze_e1 as A
from src.engine.data_loader import load_windows, eval_on
from src.engine.gp_engine import build_pset, setup_deap
from src.evaluation import newey_west_t
from src.evaluation.fast_eval import fast_rank_ic_series

INPUT_NAMES = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]


def fm_tstat_raw(f_rs, fwd, mask):
    """逐日带截距截面回归 y ~ 1 + f，返回 f 系数序列的 NW t。"""
    coefs = []
    for t in range(f_rs.shape[0]):
        v = mask[t] & np.isfinite(f_rs[t]) & np.isfinite(fwd[t])
        if v.sum() < 30:
            continue
        X = np.column_stack([np.ones(v.sum()), f_rs[t, v]])
        beta, *_ = np.linalg.lstsq(X, fwd[t, v].astype(np.float64), rcond=None)
        coefs.append(beta[-1])
    if len(coefs) < 20:
        return np.nan
    return newey_west_t(pd.Series(coefs))


def eval_sent(sent, data, pset, key):
    """对送审候选求验证期/测试期信号，按训练方向对齐。"""
    va, te = data["val"], data["test"]
    out = []
    for c in sent:
        try:
            func = deap_gp.compile(deap_gp.PrimitiveTree.from_string(c["expr"], pset), pset)
            fv_val = eval_on(func, va); fv_test = eval_on(func, te)
        except Exception:
            continue
        if fv_val is None or fv_test is None:
            continue
        dir_key = "raw_mean" if key == "fit_raw" else "inc_mean"
        if c.get(dir_key) is None:
            continue
        sign = 1.0 if c[dir_key] > 0 else -1.0
        out.append({"c": c, "sign": sign, "val": fv_val * sign, "test": fv_test * sign})
    return out


def analyze_pair_ext(seed, w, pset):
    raw = A.load_search("raw_ic", seed, w); inc = A.load_search("incremental", seed, w)
    if raw is None or inc is None:
        return None
    n = min(len(raw), len(inc)); raw, inc = raw[:n], inc[:n]
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    va = data["val"]
    v_univ = va["tradable"].numpy()
    v_fwd, v_mask = va["fwd"].numpy(), va["mask"].numpy()
    v_base_rs = A.rank_std(va["base"].numpy(), v_univ)

    cells = {"1_raw_raw": (raw, "fit_raw"), "2_raw_inc": (raw, "fit_inc"),
             "3_inc_raw": (inc, "fit_raw"), "4_inc_inc": (inc, "fit_inc")}
    out = {"seed": seed, "test_year": w[4][:4], "cells": {}}
    sig_cache = {}
    for cell, (cands, key) in cells.items():
        sent = A.select_distinct(cands, key, data, pset, cache=sig_cache)
        ev = eval_sent(sent, data, pset, key)
        # 2026: 三种准入
        recs = []
        for e in ev:
            c, sign = e["c"], e["sign"]
            f_rs = A.rank_std(e["val"], v_univ)
            t_inc = A.fm_tstat(f_rs, v_base_rs, v_fwd, v_mask)
            t_raw = fm_tstat_raw(f_rs, v_fwd, v_mask)
            raw_ic = fast_rank_ic_series(e["val"], v_fwd, v_mask)
            raw_ic_v = raw_ic[np.isfinite(raw_ic)]
            raw_ic_mean = float(raw_ic_v.mean()) if len(raw_ic_v) else np.nan
            inc_ic = A.fast_incremental_ic_series(e["val"], v_fwd, va["base"].numpy(), v_mask)
            inc_ic_v = inc_ic[np.isfinite(inc_ic)]
            inc_mean = float(inc_ic_v.mean()) if len(inc_ic_v) else np.nan
            to = c.get("turnover")
            to_ok = (to is not None) and (to <= A.TURNOVER_CAP)
            # 方向一致性：验证期 IC 与训练方向一致
            dir_ok = (raw_ic_mean > 0)
            rec = dict(e, t_inc=float(t_inc), t_raw=float(t_raw), raw_ic_mean=raw_ic_mean,
                       inc_mean=inc_mean, turnover=to,
                       pass_inc=bool(np.isfinite(t_inc) and t_inc > A.T_GATE and inc_mean > 0 and dir_ok and to_ok),
                       pass_raw=bool(np.isfinite(t_raw) and t_raw > A.T_GATE and raw_ic_mean > 0 and to_ok))
            recs.append(rec)

        res = {}
        for variant, pred in [("none", lambda r: True),
                               ("raw_gate", lambda r: r["pass_raw"]),
                               ("inc_gate", lambda r: r["pass_inc"])]:
            sel_recs = [r for r in recs if pred(r)]
            # dedupe on validation rank correlation
            keep = []
            for r in sel_recs:
                rs = A.rank_std(r["val"], v_univ)
                dup = False
                for k in keep:
                    v = np.isfinite(rs) & np.isfinite(k["_rs"])
                    if v.sum() > 1000 and abs(np.corrcoef(rs[v], k["_rs"][v])[0, 1]) > 0.9:
                        dup = True; break
                if not dup:
                    r["_rs"] = rs; keep.append(r)
            # downstream needs "_val","_test"
            for r in keep:
                r["_val"], r["_test"] = r["val"], r["test"]
            b, bs = A.downstream(data, keep)
            d = bs - b
            res[variant] = {"n_sent": len(recs), "n_sel": len(keep),
                            "D_mean": float(np.nanmean(d)),
                            "D_series": np.nan_to_num(d, nan=0.0).tolist(),
                            "ic_B": float(np.nanmean(b)), "ic_BS": float(np.nanmean(bs))}
        out["cells"][cell] = res
    return out


def work(args):
    seed, w = args
    pset = build_pset(INPUT_NAMES); setup_deap(pset)
    return analyze_pair_ext(seed, w, pset)


if __name__ == "__main__":
    tasks = [(s, w) for w in A.WINDOWS for s in A.SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = [r for r in ex.map(work, tasks) if r is not None]
    with open("results/e1_v2/gate_variants.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs in {time.time()-t0:.0f}s", flush=True)
