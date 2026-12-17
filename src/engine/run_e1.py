"""
E1 四格对照实验 —— 搜索阶段。

搜索反馈两种（raw_ic / incremental），每次搜索保存全部去重候选及其训练期两种分数。
四格（搜索反馈 × 事后重排）在 analyze_e1.py 中离线完成：
  ① raw/raw  ② raw/inc  ③ inc/raw  ④ inc/inc
主要比较：④ − ②（预先指定）。

用法:
    python src/engine/run_e1.py --search-mode incremental --seed 42 \
        --train 20170101 20191231 --val 20200101 20201231 --test-end 20211231
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import argparse
import gzip
import hashlib
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
from deap import tools, algorithms, gp as deap_gp

from src.engine.operators import set_device
from src.engine.gp_engine import build_pset, setup_deap, compile_expr, expr_node_count
from src.engine.data_loader import load_windows, eval_on
from src.evaluation.fast_eval import (
    fast_rank_ic_series, fast_incremental_ic_series, fast_turnover,
)

warnings.filterwarnings("ignore")

# 统一惩罚系数（两组完全相同，只换相关序列）
TURNOVER_PENALTY = 0.1
PARSIMONY_PENALTY = 0.005
MIN_VALID_DAYS = 20
OUT_DIR = Path("results/e1_v2")


def icir(ics):
    """返回 (mean, icir, n)；有效日不足或方差为零时 icir=None。"""
    v = ics[np.isfinite(ics)]
    if len(v) < MIN_VALID_DAYS:
        return None, None, len(v)
    s = v.std(ddof=1)
    if s < 1e-10:
        return float(v.mean()), None, len(v)
    return float(v.mean()), float(v.mean() / s), len(v)


def score_period(fv, period, cache=None):
    """在一个期间上计算候选的裸 IC、偏秩 IC 与换手（全部基于秩，口径统一）。"""
    fwd = period["fwd"].numpy()
    mask = period["mask"].numpy()
    base = period["base"].numpy()
    raw = fast_rank_ic_series(fv, fwd, mask)
    inc = fast_incremental_ic_series(fv, fwd, base, mask, cache=cache)
    to = fast_turnover(fv, mask)
    to_v = to[np.isfinite(to)]
    rm, ri, rn = icir(raw)
    im, ii, inn = icir(inc)
    return {
        "raw_mean": rm, "raw_icir": ri, "raw_n": rn,
        "inc_mean": im, "inc_icir": ii, "inc_n": inn,
        "turnover": float(to_v.mean()) if len(to_v) else None,
    }


def fitness_from(sc, nodes, kind):
    """统一的训练分数 s = |ICIR| − λ_T·T − λ_N·N。"""
    key = "raw_icir" if kind == "raw_ic" else "inc_icir"
    if sc[key] is None or sc["turnover"] is None:
        return -999.0
    return (abs(sc[key]) - TURNOVER_PENALTY * sc["turnover"]
            - PARSIMONY_PENALTY * nodes)


def signal_hash(fv):
    """按数值信号去重：截面秩的粗量化指纹，捕获同一信号的不同写法。"""
    sample = fv[::10, ::7]
    with np.errstate(invalid="ignore"):
        q = np.round(np.nan_to_num(sample, nan=-9.9e9), 6)
    return hashlib.md5(q.tobytes()).hexdigest()[:16]


def run_search(search_mode, seed, train, val, test_end, budget=3000,
               pop_size=300, max_gen=40, max_stocks=800, max_depth=4,
               out_dir=OUT_DIR, tag=""):
    """
    运行一次 GP 搜索。预算按"通过数值检查的去重表达式数"计费，两组相同。
    搜索只读取训练期标签；验证/测试期在 analyze_e1.py 中使用。
    """
    set_device("cpu")
    random.seed(seed)
    np.random.seed(seed)
    name = f"{search_mode}{tag}_seed{seed}_{train[0]}_{val[1]}"
    print(f"\n=== E1 search={search_mode} seed={seed} budget={budget} "
          f"train={train} val={val} ===", flush=True)

    data, input_names, stocks = load_windows(*train, *val, max_stocks=max_stocks,
                                             test_end=test_end)
    tr = data["train"]
    pset = build_pset(input_names)
    toolbox = setup_deap(pset, max_depth=max_depth)

    by_expr = {}       # 表达式文本 -> fitness（重复复用）
    by_signal = {}     # 数值指纹 -> 首个表达式（同一信号不同写法）
    log = []           # 全部提议，含重复与失败
    counter = {"valid": 0, "proposals": 0}
    cache = {}

    def evaluate(ind):
        counter["proposals"] += 1
        expr = str(ind)
        if expr in by_expr:
            log.append({"expr": expr, "status": "dup_expr"})
            return (by_expr[expr],)
        if counter["valid"] >= budget:
            by_expr[expr] = -999.0
            log.append({"expr": expr, "status": "over_budget"})
            return (-999.0,)
        fv = eval_on(compile_expr(ind, pset), tr)
        if fv is None:
            by_expr[expr] = -999.0
            log.append({"expr": expr, "status": "invalid"})
            return (-999.0,)
        sig = signal_hash(fv)
        if sig in by_signal:
            fit = by_expr[by_signal[sig]]
            by_expr[expr] = fit
            log.append({"expr": expr, "status": "dup_signal", "same_as": by_signal[sig]})
            return (fit,)
        sc = score_period(fv, tr, cache)
        nodes = expr_node_count(ind)
        f_raw, f_inc = fitness_from(sc, nodes, "raw_ic"), fitness_from(sc, nodes, "incremental")
        fit = f_inc if search_mode == "incremental" else f_raw
        by_expr[expr], by_signal[sig] = fit, expr
        status = "valid" if fit > -900 else "degenerate"
        if status == "valid":
            counter["valid"] += 1
        log.append({"expr": expr, "status": status, "nodes": nodes,
                    "fit_raw": f_raw, "fit_inc": f_inc, **sc})
        return (fit,)

    toolbox.register("evaluate", evaluate)
    pop = toolbox.population(n=pop_size)
    t0 = time.time()
    gen_log = []
    # 手写进化循环：预算耗尽即停，代数只是上限
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    for g in range(max_gen):
        if counter["valid"] >= budget:
            break
        offspring = algorithms.varAnd(toolbox.select(pop, len(pop)), toolbox, 0.7, 0.2)
        for ind in offspring:
            if not ind.fitness.valid:
                ind.fitness.values = toolbox.evaluate(ind)
        pop = offspring
        fits = [i.fitness.values[0] for i in pop if i.fitness.values[0] > -900]
        gen_log.append({"gen": g, "valid": counter["valid"],
                        "max": max(fits) if fits else None,
                        "mean": float(np.mean(fits)) if fits else None})
        print(f"  gen {g:2d} valid={counter['valid']:5d} "
              f"max={gen_log[-1]['max']} t={time.time()-t0:.0f}s", flush=True)

    elapsed = time.time() - t0
    stats = {s: sum(1 for x in log if x["status"] == s)
             for s in ["valid", "degenerate", "invalid", "dup_expr", "dup_signal", "over_budget"]}
    print(f"  完成 {elapsed:.0f}s, {stats}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "search_mode": search_mode, "seed": seed, "train": train, "val": val,
        "test_end": test_end, "budget": budget, "pop_size": pop_size,
        "max_gen": max_gen, "gens_run": len(gen_log), "max_depth": max_depth,
        "max_stocks": max_stocks, "n_stocks": len(stocks),
        "turnover_penalty": TURNOVER_PENALTY, "parsimony_penalty": PARSIMONY_PENALTY,
        "elapsed_s": elapsed, "proposals": counter["proposals"], "status_counts": stats,
        "gen_log": gen_log,
    }
    with gzip.open(out_dir / f"{name}.json.gz", "wt") as f:
        json.dump({"meta": meta, "log": log}, f, ensure_ascii=False, default=float)
    print(f"  已保存 {out_dir / (name + '.json.gz')}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-mode", choices=["raw_ic", "incremental"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", nargs=2, default=["20170101", "20191231"])
    ap.add_argument("--val", nargs=2, default=["20200101", "20201231"])
    ap.add_argument("--test-end", default="20211231")
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--pop-size", type=int, default=300)
    ap.add_argument("--max-gen", type=int, default=40)
    ap.add_argument("--max-stocks", type=int, default=800)
    a = ap.parse_args()
    run_search(a.search_mode, a.seed, tuple(a.train), tuple(a.val), a.test_end,
               a.budget, a.pop_size, a.max_gen, a.max_stocks)


if __name__ == "__main__":
    main()
