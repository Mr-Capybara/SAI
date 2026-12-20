"""
E5 分析：把 RL 生成器的候选池接入与 GP 完全相同的评价流程。

对每个 (窗口, 种子)：
  1. 四格（analyze_e1.analyze_pair，预算对齐、前 K 个不同信号、验证准入、D_t）
  2. 同数对照（run_matched_control.run_pair：入选 vs 同数随机）
  3. 经济终点（run_e4_economic.run_pair_r：多头净超额，共同评估集）
结果写入 results/e5_rl/{four_grid,matched_control,e4_economic}.json
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gzip, json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

from src.engine import analyze_e1 as A
from src.engine.gp_engine import build_pset, setup_deap
from src.engine import run_matched_control as MC
from src.engine import run_e4_economic as E4

IN_DIR = Path("results/e5_rl")
MODE_FILE = {"raw_ic": "raw", "incremental": "incremental"}


def load_search_rl(mode, seed, w):
    p = IN_DIR / f"{MODE_FILE[mode]}_seed{seed}_{w[0]}_{w[3]}.json.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        obj = json.load(f)
    return [x for x in obj["log"] if x["status"] == "valid"]


def work(args):
    seed, w = args
    A.load_search = load_search_rl          # 子进程内替换候选来源，其余流程不变
    pset = build_pset(MC.INPUT_NAMES)
    setup_deap(pset)
    r = A.analyze_pair(seed, w, pset)
    if r is None:
        return None
    mc = MC.run_pair(r, pset)
    econ = E4.run_pair_r(r)
    return {"four_grid": r, "matched": mc, "econ": econ}


if __name__ == "__main__":
    tasks = [(s, w) for w in A.WINDOWS for s in A.SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = [x for x in ex.map(work, tasks) if x is not None]
    for key in ("four_grid", "matched", "econ"):
        out = [x[key] for x in res]
        name = {"four_grid": "four_grid", "matched": "matched_control", "econ": "e4_economic"}[key]
        with open(IN_DIR / f"{name}.json", "w") as f:
            json.dump(out, f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs, {time.time()-t0:.0f}s", flush=True)
