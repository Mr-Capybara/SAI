"""
E2a 假因子检验（修正流水线版）。

对全样本期的股票标签施加固定随机置换（对输入特征做股票列置换），
整段历史共用同一置换；在假数据上运行与 E1 格 ④ 完全相同的
增量搜索（budget 3000, pop 300, max_gen 40）+ 验证准入流程。
任何通过准入的因子都是假发现。

用法:
    python src/engine/run_e2a_placebo.py --n-perms 20 --workers 14
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, hashlib, json, random, time, warnings
from pathlib import Path

import numpy as np
from deap import algorithms

from src.engine.operators import set_device
from src.engine.data_loader import load_windows, eval_on
from src.engine.gp_engine import build_pset, setup_deap, compile_expr, expr_node_count
from src.engine.run_e1 import score_period, fitness_from, signal_hash
from src.engine import analyze_e1 as A

warnings.filterwarnings("ignore")

TRAIN = ("20170101", "20191231")
VAL = ("20200101", "20201231")
OUT_DIR = Path("results/e2a_v2")


def run_placebo(perm_seed, gp_seed=42, budget=3000, pop_size=300, max_gen=40,
                max_stocks=800, max_depth=4):
    set_device("cpu")
    random.seed(gp_seed)
    np.random.seed(gp_seed)

    data, input_names, stocks = load_windows(*TRAIN, *VAL, max_stocks=max_stocks,
                                              test_end=None)
    N = len(stocks)
    perm = np.random.RandomState(perm_seed).permutation(N)
    # 固定置换：打乱所有输入特征的股票列（等价于打乱标签的截面配对）
    for pname in ("train", "val"):
        d = data[pname]
        d["inputs_full"] = {k: v[:, perm] for k, v in d["inputs_full"].items()}
        d["base"] = d["base"][:, perm]
    # admit() 需要 data["test"]；假因子实验只看准入，test 设为 val 即可
    data["test"] = data["val"]

    tr = data["train"]
    pset = build_pset(input_names)
    toolbox = setup_deap(pset, max_depth=max_depth)

    by_expr, by_signal, log = {}, {}, []
    counter = {"valid": 0, "proposals": 0}
    cache = {}
    fwd_np = tr["fwd"].numpy(); mask_np = tr["mask"].numpy(); base_np = tr["base"].numpy()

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
        f_raw = fitness_from(sc, nodes, "raw_ic")
        f_inc = fitness_from(sc, nodes, "incremental")
        fit = f_inc
        by_expr[expr], by_signal[sig] = fit, expr
        status = "valid" if fit > -900 else "degenerate"
        if status == "valid":
            counter["valid"] += 1
        log.append({"expr": expr, "status": status, "nodes": nodes,
                    "fit_raw": f_raw, "fit_inc": f_inc, **sc})
        return (fit,)

    toolbox.register("evaluate", evaluate)
    t0 = time.time()
    pop = toolbox.population(n=pop_size)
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

    elapsed = time.time() - t0
    cands = [x for x in log if x["status"] == "valid"]
    sent = A.select_distinct(cands, "fit_inc", data, pset)
    recs = A.admit(sent, data, pset, "fit_inc")
    sel = A.dedupe_admitted(recs, data)
    n_pass = sum(1 for r in recs if r["admitted"])

    out = {"perm_seed": int(perm_seed), "gp_seed": gp_seed,
           "n_valid": counter["valid"], "n_sent": len(recs),
           "n_pass_gate": int(n_pass), "n_dedup": len(sel),
           "elapsed_s": elapsed}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"placebo_perm{perm_seed}.json").write_text(json.dumps(out, indent=2))
    print(f"[perm {perm_seed}] valid={counter['valid']} sent={len(recs)} "
          f"pass={n_pass} dedup={len(sel)} t={elapsed:.0f}s", flush=True)
    return out


def work(perm_seed):
    return run_placebo(perm_seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perms", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    seeds = [a.seed_start + i for i in range(a.n_perms)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(work, seeds))
    npass = sum(r["n_pass_gate"] for r in res)
    print(f"\n=== E2a 完成: {len(res)} 次置换, 共 {npass} 个因子通过准入, {time.time()-t0:.0f}s ===")
    (OUT_DIR / "summary.json").write_text(json.dumps(
        {"n_perms": len(res), "total_pass": int(npass),
         "max_pass": int(max(r["n_pass_gate"] for r in res)),
         "any_admit_perms": int(sum(r["n_pass_gate"] > 0 for r in res)),
         "results": res}, indent=2))
