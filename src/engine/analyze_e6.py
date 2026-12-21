"""
E6 分析：AlphaGen 候选池接入与 GP 完全相同的评价流程（四格 / 同数对照 / 经济终点）。

--baseline raw_ic（默认）：四格的"裸反馈"组为 raw_ic 奖励，与 GP、E5 口径一致。
--baseline native       ：把 AlphaGen 原生线性因子池奖励当作对照组，
                           回答"增量反馈是否优于 AlphaGen 自带的池奖励"。
结果写入 results/e6_alphagen/{four_grid,matched_control,e4_economic}[_native].json
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, gzip, json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

from src.engine import analyze_e1 as A
from src.engine.gp_engine import build_pset, setup_deap
from src.engine import run_matched_control as MC
from src.engine import run_e4_economic as E4

IN_DIR = Path("results/e6_alphagen")
MODE_FILE = {"raw_ic": "raw_ic", "incremental": "incremental"}


def load_search_ag(mode, seed, w):
    p = IN_DIR / f"{MODE_FILE[mode]}_seed{seed}_{w[0]}_{w[3]}.json.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        obj = json.load(f)
    return [x for x in obj["log"] if x["status"] == "valid"]


def work(args):
    seed, w, baseline = args
    MODE_FILE["raw_ic"] = baseline
    A.load_search = load_search_ag          # 子进程内替换候选来源，其余流程不变
    pset = build_pset(MC.INPUT_NAMES)
    setup_deap(pset)
    r = A.analyze_pair(seed, w, pset)
    if r is None:
        return None
    mc = MC.run_pair(r, pset)
    econ = E4.run_pair_r(r)
    return {"four_grid": r, "matched": mc, "econ": econ}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=["raw_ic", "native"], default="raw_ic")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tasks = [(s, w, a.baseline) for w in A.WINDOWS for s in A.SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = [x for x in ex.map(work, tasks) if x is not None]
    suffix = "" if a.baseline == "raw_ic" else "_native"
    for key, name in (("four_grid", "four_grid"), ("matched", "matched_control"),
                      ("econ", "e4_economic")):
        with open(IN_DIR / f"{name}{suffix}.json", "w") as f:
            json.dump([x[key] for x in res], f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs, {time.time()-t0:.0f}s", flush=True)
