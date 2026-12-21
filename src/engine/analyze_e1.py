"""
E1 四格分析（离线，不再跑 GP）。

对每个 (窗口, 种子)：
  1. 读取 raw_ic 与 incremental 两次搜索的全部有效候选
  2. 各自按训练期 fit_raw 或 fit_inc 重排，取前 K 个不同信号 → 四格候选集
  3. 验证期冻结准入：Fama-MacBeth（秩标准化特征，带截距，控制 7 个基准）
     候选系数 NW t 按训练方向 > 3，验证期偏秩 IC 与训练同向，换手 ≤ 上限
  4. 测试期主终点：岭回归 h_B 与 h_{B+S} 的逐日 RankIC 差 D_t
     （无入选时 D_t = 0）

方向只由训练期决定，验证/测试期不得翻向。
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import gzip
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from deap import gp as deap_gp
from scipy.stats import rankdata

from src.engine.data_loader import load_windows, eval_on, eval_expr
from src.engine.gp_engine import build_pset, setup_deap
from src.engine.run_e1_full import WINDOWS, SEEDS
from src.evaluation import newey_west_t
from src.evaluation.fast_eval import fast_incremental_ic_series

warnings.filterwarnings("ignore")

TOP_K = 10            # 每格送审候选数
T_GATE = 3.0          # 验证期 NW t 门槛
TURNOVER_CAP = 0.5    # 日均排名换手上限（1 − 秩自相关）
RIDGE_ALPHA = 0.01    # 岭回归正则 λ（目标为 λ·n·I），两组相同
FIT_WINDOW = 250      # 岭回归滚动拟合窗口（交易日）
LABEL_LAG = 6         # 标签到期所需交易日（T+6 卖出）
REFIT_EVERY = 20      # 每 20 个交易日重新拟合
IN_DIR = Path("results/e1_v2")


def load_search(mode, seed, w):
    p = IN_DIR / f"{mode}_seed{seed}_{w[0]}_{w[3]}.json.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        obj = json.load(f)
    return [x for x in obj["log"] if x["status"] == "valid"]


def top_k(cands, key, k=TOP_K):
    """按训练期分数取前 k 个（候选已按数值信号去重）。"""
    c = [x for x in cands if x[key] > -900]
    return sorted(c, key=lambda x: x[key], reverse=True)[:k]


DISTINCT_CORR = 0.9   # 信号相关超过此值视为同一信号
MIN_FEAT_COVERAGE = 0.5   # 下游模型特征的最低有效覆盖率（评估掩码内）


def _signal_rs(expr, period, pset, cache):
    """在给定期间上求信号并做截面秩标准化；带缓存。"""
    if expr in cache:
        return cache[expr]
    try:
        fv = eval_expr(expr, period, pset)
        if fv is None:
            rs = None
        else:
            rs = rank_std(fv, period["tradable"].numpy())
    except Exception:
        rs = None
    cache[expr] = rs
    return rs


def select_distinct(cands, key, data, pset, k=TOP_K, corr_thr=DISTINCT_CORR,
                    cache=None):
    """
    按训练期分数从高到低，贪心选取 k 个训练期截面秩相关 < corr_thr 的不同信号。
    相关性只用训练期计算，不使用验证/测试信息。
    """
    if cache is None:
        cache = {}
    tr = data["train"]
    chosen, chosen_rs = [], []
    for c in sorted([x for x in cands if x[key] > -900],
                    key=lambda x: x[key], reverse=True):
        if len(chosen) >= k:
            break
        rs = _signal_rs(c["expr"], tr, pset, cache)
        if rs is None:
            continue
        dup = False
        for s in chosen_rs:
            v = np.isfinite(rs) & np.isfinite(s)
            if v.sum() > 1000 and abs(np.corrcoef(rs[v], s[v])[0, 1]) > corr_thr:
                dup = True
                break
        if not dup:
            chosen.append(c)
            chosen_rs.append(rs)
    return chosen


def rank_std(x, universe):
    """
    截面平均秩再标准化；universe 为当日可交易股票（不依赖未来标签）。
    x: (T, N) 或 (T, N, K)。无效位置为 NaN。
    """
    if x.ndim == 3:
        return np.stack([rank_std(x[:, :, k], universe) for k in range(x.shape[2])], axis=2)
    x = np.where(universe & np.isfinite(x), x.astype(np.float64), np.nan)
    r = rankdata(x, axis=1, nan_policy="omit")
    n = np.isfinite(r).sum(axis=1, keepdims=True)
    mu = np.nanmean(r, axis=1, keepdims=True)
    sd = np.nanstd(r, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (r - mu) / sd
    out[(n < 30).ravel() | (sd < 1e-12).ravel()] = np.nan
    return out


def fm_tstat(f_rs, base_rs, fwd, mask):
    """逐日带截距截面回归 y ~ 1 + base + f，返回 f 系数序列的 NW t。"""
    coefs = []
    K = base_rs.shape[2]
    for t in range(f_rs.shape[0]):
        v = mask[t] & np.isfinite(f_rs[t]) & np.isfinite(fwd[t])
        v &= np.all(np.isfinite(base_rs[t]), axis=1)
        if v.sum() < max(30, K + 5):
            continue
        X = np.column_stack([np.ones(v.sum()), base_rs[t, v], f_rs[t, v]])
        beta, *_ = np.linalg.lstsq(X, fwd[t, v].astype(np.float64), rcond=None)
        coefs.append(beta[-1])
    if len(coefs) < 20:
        return np.nan
    return newey_west_t(pd.Series(coefs))


def ridge_rankic(feats, fwd, mask, n_hist, eval_mask=None):
    """
    滚动岭回归的逐日样本外 RankIC。
    feats: (T, N, P) 秩标准化特征，前 n_hist 天是历史（仅用于拟合），之后是评估期。
    在评估期第 t 天，只用 exit 已到期的样本（t' ≤ t − LABEL_LAG）拟合。
    eval_mask: 评估期统一的股票掩码（B 与 B+S 必须用同一批股票/日期）。
    返回评估期 (T − n_hist,) 的 RankIC 序列。
    """
    T, N, P = feats.shape
    out = np.full(T - n_hist, np.nan)
    beta = None
    for t in range(n_hist, T):
        if beta is None or (t - n_hist) % REFIT_EVERY == 0:
            lo, hi = max(0, t - LABEL_LAG - FIT_WINDOW), t - LABEL_LAG
            X = feats[lo:hi].reshape(-1, P)
            y = fwd[lo:hi].reshape(-1)
            v = mask[lo:hi].reshape(-1) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
            if v.sum() > 1000:
                Xv, yv = X[v], y[v] - y[v].mean()
                # 特征已秩标准化，λ·n 形式使正则强度与样本量无关
                beta = np.linalg.solve(Xv.T @ Xv + RIDGE_ALPHA * len(yv) * np.eye(P),
                                       Xv.T @ yv)
        if beta is None:
            continue
        v = mask[t] & np.isfinite(fwd[t]) & np.all(np.isfinite(feats[t]), axis=1)
        if eval_mask is not None:
            v = v & eval_mask[t]
        if v.sum() < 30:
            continue
        pred = feats[t, v] @ beta
        if pred.std() < 1e-12:
            continue
        out[t - n_hist] = np.corrcoef(rankdata(pred), rankdata(fwd[t, v]))[0, 1]
    return out


def stack_periods(*periods):
    """把相邻期间（如 val+test）沿时间拼接，用于给测试期提供到期历史。"""
    fwd = np.concatenate([p["fwd"].numpy() for p in periods])
    mask = np.concatenate([p["mask"].numpy() for p in periods])
    base = np.concatenate([p["base"].numpy() for p in periods])
    return fwd, mask, base


def admit(cands, data, pset, key):
    """
    验证期准入。方向 = 训练期对应分数的符号（raw 格用 raw_mean，inc 格用 inc_mean）。
    返回入选候选列表（每项附带 val/test 信号，已乘方向）。
    """
    va = data["val"]
    v_univ = va["tradable"].numpy()
    v_fwd, v_mask = va["fwd"].numpy(), va["mask"].numpy()
    v_base_rs = rank_std(va["base"].numpy(), v_univ)
    dir_key = "raw_mean" if key == "fit_raw" else "inc_mean"
    admitted = []
    for c in cands:
        fv_val = eval_expr(c["expr"], va, pset)
        fv_test = eval_expr(c["expr"], data["test"], pset)
        if fv_val is None or fv_test is None or c.get(dir_key) is None:
            continue
        sign = 1.0 if c[dir_key] > 0 else -1.0
        f_rs = rank_std(fv_val, v_univ) * sign
        t_fm = fm_tstat(f_rs, v_base_rs, v_fwd, v_mask)
        inc_val = fast_incremental_ic_series(fv_val * sign, v_fwd, va["base"].numpy(), v_mask)
        inc_val_mean = np.nanmean(inc_val)
        ok = (np.isfinite(t_fm) and t_fm > T_GATE and inc_val_mean > 0
              and c["turnover"] is not None and c["turnover"] <= TURNOVER_CAP)
        rec = {"expr": c["expr"], "sign": sign, "t_fm_val": float(t_fm),
               "inc_val_mean": float(inc_val_mean), "turnover": c["turnover"],
               "admitted": bool(ok)}
        if ok:
            rec["_val"], rec["_test"] = fv_val * sign, fv_test * sign
        admitted.append(rec)
    return admitted


def dedupe_admitted(recs, data, max_corr=0.9):
    """按训练分数顺序去冗余：与已入选者验证期秩相关 > max_corr 的丢弃。"""
    keep = []
    univ = data["val"]["tradable"].numpy()
    for r in [x for x in recs if x["admitted"]]:
        rs = rank_std(r["_val"], univ)
        dup = False
        for k in keep:
            v = np.isfinite(rs) & np.isfinite(k["_rs"])
            if v.sum() > 1000 and abs(np.corrcoef(rs[v], k["_rs"][v])[0, 1]) > max_corr:
                dup = True
                break
        if not dup:
            r["_rs"] = rs
            keep.append(r)
    return keep


def downstream(data, selected):
    """
    测试期主终点：h_B 与 h_{B+S} 的逐日 RankIC 及差 D_t。
    验证期作为到期历史，拟合只用已到期标签；两组仅特征集合不同。
    """
    va, te = data["val"], data["test"]
    fwd, mask, base = stack_periods(va, te)
    univ = np.concatenate([va["tradable"].numpy(), te["tradable"].numpy()])
    base_rs = rank_std(base, univ)
    n_hist = len(va["dates"])
    # 截面上几乎处处无差异的信号（如数值精度导致的常数）无法进入模型，按覆盖率剔除；
    # 否则它会把统一评估集清空。所有组同一规则。
    new = [rank_std(np.concatenate([s["_val"], s["_test"]]), univ) for s in selected]
    new = [x for x in new if np.isfinite(x[mask]).mean() >= MIN_FEAT_COVERAGE]
    if not new:
        ic_b = ridge_rankic(base_rs, fwd, mask, n_hist)
        return ic_b, ic_b.copy()
    new = np.stack(new, axis=2)
    feats_all = np.concatenate([base_rs, new], axis=2)
    # 统一评估集：B 与 B+S 必须在完全相同的日期和股票上比较
    common = mask & np.isfinite(fwd) & np.all(np.isfinite(feats_all), axis=2)
    ic_b = ridge_rankic(base_rs, fwd, mask, n_hist, eval_mask=common)
    ic_bs = ridge_rankic(feats_all, fwd, mask, n_hist, eval_mask=common)
    return ic_b, ic_bs


def analyze_pair(seed, w, pset):
    """一个 (种子, 窗口) 的四格结果。"""
    raw = load_search("raw_ic", seed, w)
    inc = load_search("incremental", seed, w)
    if raw is None or inc is None:
        return None
    # 预算对齐：两组按评估顺序截到相同的有效候选数（日志本身按评估顺序记录）
    n_budget = min(len(raw), len(inc))
    raw, inc = raw[:n_budget], inc[:n_budget]
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    cells = {"1_raw_raw": (raw, "fit_raw"), "2_raw_inc": (raw, "fit_inc"),
             "3_inc_raw": (inc, "fit_raw"), "4_inc_inc": (inc, "fit_inc")}
    out = {"seed": seed, "test_year": w[4][:4], "n_budget": n_budget, "cells": {}}
    ic_b = None
    sig_cache = {}
    for cell, (cands, key) in cells.items():
        sent = select_distinct(cands, key, data, pset, cache=sig_cache)
        recs = admit(sent, data, pset, key)
        sel = dedupe_admitted(recs, data)
        b, bs = downstream(data, sel)
        ic_b = b if ic_b is None else ic_b
        d = bs - b
        out["cells"][cell] = {
            "n_sent": len(recs), "n_admitted": len(sel),
            "exprs": [s["expr"] for s in sel],
            "gate": [{k: v for k, v in r.items() if not k.startswith("_")} for r in recs],
            "D_mean": float(np.nanmean(d)), "D_series": np.nan_to_num(d, nan=0.0).tolist(),
            "ic_BS_mean": float(np.nanmean(bs)),
        }
        print(f"    {cell}: 送审 {len(recs)} 入选 {len(sel)} D={np.nanmean(d):+.4f}", flush=True)
    out["ic_B_mean"] = float(np.nanmean(ic_b))
    return out


def main():
    pset = build_pset(["open_adj", "high_adj", "low_adj", "close_adj",
                       "vol", "amount", "turnover_rate_f", "total_mv"])
    setup_deap(pset)
    results = []
    for w in WINDOWS:
        for s in SEEDS:
            print(f"  test={w[4][:4]} seed={s}", flush=True)
            r = analyze_pair(s, w, pset)
            if r:
                results.append(r)
    with open(IN_DIR / "four_grid.json", "w") as f:
        json.dump(results, f, ensure_ascii=False)
    summarize(results)


def summarize(results):
    """先对同一测试年的种子取均值，再报告逐年和跨年结果。"""
    rows = []
    for r in results:
        for cell, c in r["cells"].items():
            rows.append({"year": r["test_year"], "seed": r["seed"], "cell": cell,
                         "D": c["D_mean"], "n_adm": c["n_admitted"]})
    df = pd.DataFrame(rows)
    if df.empty:
        print("无结果")
        return
    piv = df.pivot_table(index="year", columns="cell", values="D", aggfunc="mean")
    piv["4-2"] = piv["4_inc_inc"] - piv["2_raw_inc"]
    piv["2-1"] = piv["2_raw_inc"] - piv["1_raw_raw"]
    print("\n逐年 D_t 均值（种子平均）:")
    print(piv.round(4).to_string())
    print("\n入选数（种子平均）:")
    print(df.pivot_table(index="year", columns="cell", values="n_adm").round(1).to_string())
    piv.to_csv(IN_DIR / "four_grid_by_year.csv")


if __name__ == "__main__":
    main()
