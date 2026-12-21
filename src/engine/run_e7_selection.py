"""
E7 选择规则对比（离线，复用 GP / AlphaGen 已有候选池，不再搜索）。

回答"为什么不用更简单的办法"：同一批候选、同一下游评价，只换"送审排序 + 准入"规则。

送审排序（取前 10 个训练期互不相同的信号）：
  raw      : 训练期裸 |ICIR| 分数（传统做法）
  corr07   : 裸分数排序，但跳过与任一存量因子训练期秩相关 |ρ| > 0.7 的候选（常见的相关性过滤）
  corr05   : 同上，阈值 0.5
  inc      : 训练期偏秩增量分数（本方法）
准入：
  none     : 不设准入（送审候选去重后全部入模）
  raw_t3   : 验证期裸 IC 的 FM t > 3、方向一致、换手上限（传统准入）
  inc_t{2,3,4} : 验证期控制存量因子的 FM t > {2,3,4}、偏秩 IC > 0、换手上限（本方法；3 为主设置）
固定入选数：每种组合另报只取前 k（k=1,2,3）个入选因子时的 D_t，排除"入选数量不同"的混杂。

用法: python src/engine/run_e7_selection.py --gen gp|ag --pool raw_ic|incremental
输出: results/e7_selection/{gen}_{pool}.json
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, gzip, json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

import numpy as np

from src.engine import analyze_e1 as A
from src.engine.data_loader import load_windows, eval_expr
from src.engine.gp_engine import build_pset, setup_deap
from src.engine.run_analyze_gate_variants import fm_tstat_raw
from src.evaluation.fast_eval import fast_rank_ic_series, fast_incremental_ic_series

INPUT_NAMES = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]
GEN_DIR = {"gp": Path("results/e1_v2"), "ag": Path("results/e6_alphagen")}
OUT_DIR = Path("results/e7_selection")
RANKERS = ["raw", "corr07", "corr05", "inc"]
GATES = ["none", "raw_t3", "inc_t2", "inc_t3", "inc_t4"]
TOPK = [1, 2, 3]


def load_pool(gen, mode, seed, w):
    p = GEN_DIR[gen] / f"{mode}_seed{seed}_{w[0]}_{w[3]}.json.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return [x for x in json.load(f)["log"] if x["status"] == "valid"]


def max_base_corr(rs, base_rs):
    """候选与各存量因子训练期秩标准化值的最大 |相关|（全样本池化）。"""
    best = 0.0
    for k in range(base_rs.shape[2]):
        b = base_rs[:, :, k]
        v = np.isfinite(rs) & np.isfinite(b)
        if v.sum() > 1000:
            best = max(best, abs(np.corrcoef(rs[v], b[v])[0, 1]))
    return best


def select(cands, ranker, data, pset, cache, base_rs_tr):
    key = "fit_inc" if ranker == "inc" else "fit_raw"
    thr = {"corr07": 0.7, "corr05": 0.5}.get(ranker)
    tr = data["train"]
    chosen, chosen_rs = [], []
    for c in sorted([x for x in cands if x[key] > -900], key=lambda x: x[key], reverse=True):
        if len(chosen) >= A.TOP_K:
            break
        rs = A._signal_rs(c["expr"], tr, pset, cache)
        if rs is None:
            continue
        if thr is not None:
            ck = ("bc", c["expr"])
            if ck not in cache:
                cache[ck] = max_base_corr(rs, base_rs_tr)
            if cache[ck] > thr:
                continue
        dup = False
        for s in chosen_rs:
            v = np.isfinite(rs) & np.isfinite(s)
            if v.sum() > 1000 and abs(np.corrcoef(rs[v], s[v])[0, 1]) > A.DISTINCT_CORR:
                dup = True
                break
        if not dup:
            chosen.append(c)
            chosen_rs.append(rs)
    return chosen, key


def val_stats(sent, key, data, pset, vcache):
    """送审候选的验证期统计量（按训练方向对齐），带缓存。"""
    va, te = data["val"], data["test"]
    v_univ = va["tradable"].numpy()
    v_fwd, v_mask, v_base = va["fwd"].numpy(), va["mask"].numpy(), va["base"].numpy()
    v_base_rs = vcache.setdefault("_base_rs", A.rank_std(v_base, v_univ))
    dir_key = "raw_mean" if key == "fit_raw" else "inc_mean"
    out = []
    for c in sent:
        if c.get(dir_key) is None:
            continue
        sign = 1.0 if c[dir_key] > 0 else -1.0
        ck = (c["expr"], sign)
        if ck not in vcache:
            fv_val = eval_expr(c["expr"], va, pset)
            fv_test = eval_expr(c["expr"], te, pset)
            if fv_val is None or fv_test is None:
                vcache[ck] = None
            else:
                fv_val, fv_test = fv_val * sign, fv_test * sign
                f_rs = A.rank_std(fv_val, v_univ)
                raw_ic = fast_rank_ic_series(fv_val, v_fwd, v_mask)
                inc_ic = fast_incremental_ic_series(fv_val, v_fwd, v_base, v_mask)
                vcache[ck] = {
                    "expr": c["expr"], "_val": fv_val, "_test": fv_test,
                    "t_inc": float(A.fm_tstat(f_rs, v_base_rs, v_fwd, v_mask)),
                    "t_raw": float(fm_tstat_raw(f_rs, v_fwd, v_mask)),
                    "raw_ic": float(np.nanmean(raw_ic)), "inc_ic": float(np.nanmean(inc_ic)),
                    "turnover": c["turnover"],
                }
        if vcache[ck] is not None:
            out.append(vcache[ck])
    return out


def passes(r, gate):
    to_ok = r["turnover"] is not None and r["turnover"] <= A.TURNOVER_CAP
    if gate == "none":
        return True
    if gate == "raw_t3":
        return np.isfinite(r["t_raw"]) and r["t_raw"] > 3 and r["raw_ic"] > 0 and to_ok
    t = float(gate[-1])
    return np.isfinite(r["t_inc"]) and r["t_inc"] > t and r["inc_ic"] > 0 and to_ok


def run_pair(args):
    gen, pool, seed, w, lib, pre = args
    pset = build_pset(INPUT_NAMES); setup_deap(pset)
    raw = load_pool(gen, "raw_ic", seed, w)
    inc = load_pool(gen, "incremental", seed, w)
    if raw is None or inc is None:
        return None
    n = min(len(raw), len(inc))
    cands = (raw if pool == "raw_ic" else inc)[:n]
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    cands_inc = cands
    if lib != "base":
        # 换用其他存量库：排序、准入、下游基准全部改用该库；增量分数按新库重算
        from src.engine.run_e8_library import set_library, rescore
        set_library(data, lib, {p: d["base"] for p, d in data.items()})
        keep = {c["expr"] for c in sorted(cands, key=lambda x: x["fit_raw"], reverse=True)[:pre]}
        keep |= {c["expr"] for c in sorted(cands, key=lambda x: x["fit_inc"], reverse=True)[:pre]}
        cands_inc = rescore([c for c in cands if c["expr"] in keep], data, pset)
    tr = data["train"]
    base_rs_tr = A.rank_std(tr["base"].numpy(), tr["tradable"].numpy())
    cache, vcache, dcache = {}, {}, {}

    def D(sel):
        k = tuple(s["expr"] for s in sel)
        if k not in dcache:
            b, bs = A.downstream(data, sel)
            dcache[k] = float(np.nanmean(bs - b))
        return dcache[k]

    out = {"gen": gen, "pool": pool, "lib": lib, "seed": seed, "test_year": w[4][:4],
           "n_budget": n, "res": {}}
    for rk in RANKERS:
        sent, key = select(cands_inc if rk == "inc" else cands, rk, data, pset, cache, base_rs_tr)
        recs = val_stats(sent, key, data, pset, vcache)
        out["res"][rk] = {"n_sent": len(recs),
                          "sent_max_base_corr": float(np.mean([max_base_corr(
                              A._signal_rs(c["expr"], tr, pset, cache), base_rs_tr) for c in sent]))
                          if sent else None}
        for g in GATES:
            sel = A.dedupe_admitted([dict(r, admitted=passes(r, g)) for r in recs], data)
            res = {"n_sel": len(sel), "D": D(sel), "exprs": [s["expr"] for s in sel]}
            for k in TOPK:
                res[f"top{k}"] = D(sel[:k]) if len(sel) >= k else None
            out["res"][rk][g] = res
    print(f"[{gen}/{pool}] {w[4][:4]} seed={seed} " +
          " ".join(f"{rk}:{out['res'][rk]['inc_t3']['D']*1e4:+.0f}" for rk in RANKERS), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", choices=["gp", "ag"], required=True)
    ap.add_argument("--pool", choices=["raw_ic", "incremental"], default="raw_ic")
    ap.add_argument("--workers", type=int, default=21)
    ap.add_argument("--lib", choices=["base", "large"], default="base",
                    help="存量库：base=7 个（主实验），large=15 个（见 run_e8_library）")
    ap.add_argument("--pre", type=int, default=300,
                    help="换库时按新库重算增量分数的候选数（裸分数与原增量分数各前 pre 个的并集）")
    a = ap.parse_args()
    tasks = [(a.gen, a.pool, s, w, a.lib, a.pre) for w in A.WINDOWS for s in A.SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = [r for r in ex.map(run_pair, tasks) if r is not None]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if a.lib == "base" else f"_{a.lib}"
    with open(OUT_DIR / f"{a.gen}_{a.pool}{suffix}.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs {time.time()-t0:.0f}s", flush=True)
