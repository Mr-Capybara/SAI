"""
E1 四格实验批量运行：2 种搜索反馈 × 3 种子 × 7 窗口 = 42 次搜索。

每个任务是独立子进程（DEAP creator 是全局状态，不能在同一进程里并行），
用 --workers 控制并发数。已存在的结果文件会跳过，可断点续跑。

用法:
    python src/engine/run_e1_full.py --workers 12
    python src/engine/run_e1_full.py --pilot        # 1 窗口 × 1 种子试跑
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PY = "/sdd/yinzehua/envs/sai/bin/python"
OUT_DIR = Path("results/e1_v2")
LOG_DIR = OUT_DIR / "logs"

# (train_start, train_end, val_start, val_end, test_end)，测试年 2019—2025
WINDOWS = [
    ("20150101", "20171231", "20180101", "20181231", "20191231"),
    ("20160101", "20181231", "20190101", "20191231", "20201231"),
    ("20170101", "20191231", "20200101", "20201231", "20211231"),
    ("20180101", "20201231", "20210101", "20211231", "20221231"),
    ("20190101", "20211231", "20220101", "20221231", "20231231"),
    ("20200101", "20221231", "20230101", "20231231", "20241231"),
    ("20210101", "20231231", "20240101", "20241231", "20251231"),
]
SEEDS = [42, 123, 456]
MODES = ["raw_ic", "incremental"]
BUDGET = 3000



def task_name(mode, seed, w):
    return f"{mode}_seed{seed}_{w[0]}_{w[3]}"


def run_task(mode, seed, w, budget):
    name = task_name(mode, seed, w)
    out = OUT_DIR / f"{name}.json.gz"
    if out.exists():
        return name, "skip", 0.0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    cmd = [PY, "src/engine/run_e1.py", "--search-mode", mode, "--seed", str(seed),
           "--train", w[0], w[1], "--val", w[2], w[3], "--test-end", w[4],
           "--budget", str(budget)]
    t0 = time.time()
    with open(LOG_DIR / f"{name}.log", "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return name, "ok" if rc == 0 and out.exists() else f"fail(rc={rc})", time.time() - t0


def warm_cache(windows):
    """先在主进程串行构建各窗口数据缓存，避免多个子进程同时读 2GB 面板。"""
    from src.engine.data_loader import load_windows
    for w in windows:
        load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--budget", type=int, default=BUDGET)
    a = ap.parse_args()

    windows = WINDOWS[2:3] if a.pilot else WINDOWS
    seeds = SEEDS[:1] if a.pilot else SEEDS
    tasks = [(m, s, w) for w in windows for s in seeds for m in MODES]
    print(f"E1 v2: {len(tasks)} 任务, workers={a.workers}, budget={a.budget}", flush=True)

    warm_cache(windows)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_task, m, s, w, a.budget) for m, s, w in tasks]
        for f in as_completed(futs):
            name, status, dt = f.result()
            done += 1
            print(f"  [{done}/{len(tasks)}] {name}: {status} ({dt:.0f}s), "
                  f"总耗时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
