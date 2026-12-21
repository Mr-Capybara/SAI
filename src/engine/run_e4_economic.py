"""
E4 经济终点：用与 D_t 相同的滚动岭回归预测，构建多头组合并计算经济指标。

比较对象：
  B    : 只用存量因子库（7 个）
  cell : B + 该格入选因子集合（四格分别计算）

组合：
  - 每 5 个交易日调仓一次（与 fwd_ret_5d 的持有期一致）
  - 在每个调仓日 t，取预测分数最高的 10% 股票（约 80 只）等权持有
  - 基准：同一股票池内全部可买股票的等权组合（universe 等权）
  - 交易成本：双边佣金 0.05% + 印花税 0.1%(卖出) + 滑点 0.05%，按换手计
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json, warnings, time
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from deap import gp as deap_gp

from src.engine import analyze_e1 as A
from src.engine.data_loader import load_windows, eval_on, eval_expr
from src.engine.gp_engine import build_pset, setup_deap

INPUT_NAMES = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]

TOP_PCT = 0.10
REBAL = 5            # 调仓间隔（交易日）
COST_COMM = 0.0005   # 单边佣金
COST_STAMP = 0.001   # 印花税（卖出）
COST_SLIP = 0.0005   # 滑点（单边）
COST_RT = 2 * COST_COMM + COST_STAMP + 2 * COST_SLIP   # 一个完整换手的成本


def ridge_preds(feats, fwd, mask, n_hist):
    """与 analyze_e1.ridge_rankic 相同的滚动岭回归，但返回每天全股票的预测。"""
    T, N, P = feats.shape
    preds = np.full((T - n_hist, N), np.nan)
    beta = None
    for t in range(n_hist, T):
        if beta is None or (t - n_hist) % A.REFIT_EVERY == 0:
            lo, hi = max(0, t - A.LABEL_LAG - A.FIT_WINDOW), t - A.LABEL_LAG
            X = feats[lo:hi].reshape(-1, P)
            y = fwd[lo:hi].reshape(-1)
            v = mask[lo:hi].reshape(-1) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
            if v.sum() > 1000:
                Xv, yv = X[v], y[v] - y[v].mean()
                beta = np.linalg.solve(Xv.T @ Xv + A.RIDGE_ALPHA * len(yv) * np.eye(P),
                                       Xv.T @ yv)
        if beta is None:
            continue
        v = mask[t] & np.isfinite(fwd[t]) & np.all(np.isfinite(feats[t]), axis=1)
        if v.sum() < 30:
            continue
        preds[t - n_hist, v] = feats[t, v] @ beta
    return preds


def _econ(preds, fwd_te, mask_te, n_hist):
    """注意 preds[i] 对应 feats 第 n_hist+i 天。用第 i 天（测试期内）的预测选股，
    用同一行的 fwd_ret_5d（从 t+1 到 t+6 的收益）计算组合收益。"""
    T = preds.shape[0]
    nav_c, nav_b = [1.0], [1.0]
    turn_all, r_list, rb_list = [], [], []
    prev = None
    for i in range(0, T - REBAL + 1, REBAL):
        t = n_hist + i
        pr = preds[i]
        v = mask_te[t] & np.isfinite(fwd_te[t]) & np.isfinite(pr)
        if v.sum() < 50:
            continue
        idx = np.where(v)[0]
        k = max(1, int(round(TOP_PCT * len(idx))))
        sel = idx[np.argsort(-pr[idx])[:k]]
        hold = set(sel.tolist())
        if prev is None:
            to = 1.0
        else:
            to = 1.0 - len(hold & prev) / max(len(hold), 1)
        r = float(np.nanmean(fwd_te[t][sel]))
        rb = float(np.nanmean(fwd_te[t][v]))
        cost = COST_RT * to
        r_list.append(r - cost)
        rb_list.append(rb)
        turn_all.append(to)
        nav_c.append(nav_c[-1] * (1 + r - cost))
        nav_b.append(nav_b[-1] * (1 + rb))
        prev = hold
    if not r_list:
        return None
    r_arr = np.array(r_list); rb_arr = np.array(rb_list)
    n = len(r_arr)
    ann = (1 + np.mean(r_arr)) ** (50) - 1  # 每年 50 个 5 日周期
    ann_b = (1 + np.mean(rb_arr)) ** 50 - 1
    ex = r_arr - rb_arr
    ir = ex.mean() / (ex.std(ddof=1) + 1e-12) * np.sqrt(50)
    nav_c = np.array(nav_c)
    mdd = float(np.min(nav_c / np.maximum.accumulate(nav_c) - 1))
    return {"ann": float(ann), "ann_bench": float(ann_b),
            "ann_excess": float(ann - ann_b),
            "ir_excess": float(ir), "mdd": mdd,
            "turnover": float(np.mean(turn_all)), "n_rebal": n}


def run_pair(idx):
    R = json.load(open("results/e1_v2/four_grid.json"))
    return run_pair_r(R[idx])


def run_pair_r(r):
    w = [w for w in A.WINDOWS if w[4][:4] == r["test_year"]][0]
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    va, te = data["val"], data["test"]
    fwd, mask, base = A.stack_periods(va, te)
    univ = np.concatenate([va["tradable"].numpy(), te["tradable"].numpy()])
    base_rs = A.rank_std(base, univ)
    n_hist = len(va["dates"])
    pset = build_pset(INPUT_NAMES); setup_deap(pset)

    out = {"seed": r["seed"], "test_year": r["test_year"], "cells": {}}

    # 基准 B
    pb = ridge_preds(base_rs, fwd, mask, n_hist)
    out["B"] = _econ(pb, fwd[n_hist:], mask[n_hist:], 0)  # 传测试期切片，n_hist=0

    for cell, cellv in r["cells"].items():
        adm = {g["expr"]: g["sign"] for g in cellv["gate"] if g["admitted"]}
        exprs = [e for e in cellv["exprs"] if e in adm]
        if not exprs:
            out["cells"][cell] = None
            continue
        new = []
        for e in exprs:
            fv_val = eval_expr(e, va, pset); fv_test = eval_expr(e, te, pset)
            if fv_val is None or fv_test is None:
                continue
            x = A.rank_std(np.concatenate([fv_val, fv_test]), univ) * adm[e]
            if np.isfinite(x[mask]).mean() >= A.MIN_FEAT_COVERAGE:   # 与 downstream 同一规则
                new.append(x)
        if not new:
            out["cells"][cell] = None
            continue
        feats = np.concatenate([base_rs, np.stack(new, axis=2)], axis=2)
        p = ridge_preds(feats, fwd, mask, n_hist)
        # 共同评估集：B 与 B+S 必须在同一批（日期, 股票）上比较
        common = mask & np.isfinite(fwd) & np.all(np.isfinite(feats), axis=2)
        out["cells"][cell] = {
            "cell": _econ(p, fwd[n_hist:], common[n_hist:], 0),
            "B_same": _econ(pb, fwd[n_hist:], common[n_hist:], 0),
        }
    return out


def work(i):
    return run_pair(i)


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(work, range(21)))
    with open("results/e1_v2/e4_economic.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=float)
    print(f"done 21 pairs, {time.time()-t0:.0f}s", flush=True)
