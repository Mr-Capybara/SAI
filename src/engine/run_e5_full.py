"""E5 批量：2 种奖励 × 3 种子 × 7 窗口，子进程并行。"""
import sys, os, subprocess, time
sys.path.insert(0, "/home/yinzehua/project/SAI")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from src.engine.run_e1_full import WINDOWS, SEEDS

PY = "/sdd/yinzehua/envs/sai/bin/python"
BUDGET = 1000
OUT = Path("results/e5_rl"); LOGS = OUT / "logs"


def task(mode, seed, w):
    name = f"{mode}_seed{seed}_{w[0]}_{w[3]}"
    if (OUT / f"{name}.json.gz").exists():
        return name, "skip"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [PY, "src/engine/run_e5_rl.py", "--mode", mode, "--seed", str(seed),
           "--budget", str(BUDGET), "--train", w[0], w[1], "--val", w[2], w[3],
           "--test-end", w[4]]
    with open(LOGS / f"{name}.log", "w") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    return name, rc


if __name__ == "__main__":
    LOGS.mkdir(parents=True, exist_ok=True)
    tasks = [(m, s, w) for w in WINDOWS for s in SEEDS for m in ("raw", "incremental")]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=14) as ex:
        for name, rc in ex.map(lambda a: task(*a), tasks):
            print(f"[{time.time()-t0:.0f}s] {name}: {rc}", flush=True)
    print("ALL DONE", flush=True)
