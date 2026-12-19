"""并行运行四格分析（每个 (窗口, 种子) 一个进程）。"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json, time, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

from src.engine import analyze_e1 as A
from src.engine.gp_engine import build_pset, setup_deap

INPUT_NAMES = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]


def work(args):
    seed, w = args
    pset = build_pset(INPUT_NAMES)
    setup_deap(pset)
    return A.analyze_pair(seed, w, pset)


if __name__ == "__main__":
    tasks = [(s, w) for w in A.WINDOWS for s in A.SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = [r for r in ex.map(work, tasks) if r is not None]
    with open(A.IN_DIR / "four_grid.json", "w") as f:
        json.dump(results, f, ensure_ascii=False, default=float)
    print(f"完成 {len(results)} 组, {time.time()-t0:.0f}s", flush=True)
    A.summarize(results)
