"""
E6 批量：AlphaGen × 3 种奖励（raw_ic / incremental / native）× 3 种子 × 7 窗口。

--device auto：每个任务启动时挑一张空闲显存 ≥ MIN_FREE_MB 的 GPU，没有就用 CPU。
已存在的结果自动跳过，可随时中断后重跑续上。
"""
import sys, os, subprocess, time, argparse, threading
sys.path.insert(0, "/home/yinzehua/project/SAI")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from src.engine.run_e1_full import WINDOWS, SEEDS

PY = "/sdd/yinzehua/envs/sai/bin/python"
OUT = Path("results/e6_alphagen"); LOGS = OUT / "logs"
MIN_FREE_MB = 3000
_lock = threading.Lock()
_assigned = {}     # gpu -> 本脚本已分配的任务数


def pick_device(pref, max_per_gpu):
    if pref != "auto":
        return pref
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        free = []
        for line in q.strip().splitlines():
            i, tot, used = (int(x) for x in line.split(","))
            free.append((tot - used, i))
    except Exception:
        return "cpu"
    for mb, i in sorted(free, reverse=True):
        if mb >= MIN_FREE_MB and _assigned.get(i, 0) < max_per_gpu:
            _assigned[i] = _assigned.get(i, 0) + 1
            return f"cuda:{i}"
    return "cpu"


def _launch(mode, seed, w, a, dev):
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS=str(a.threads))
    cmd = [PY, "-m", "src.engine.run_e6_alphagen", "--mode", mode, "--seed", str(seed),
           "--budget", str(a.budget), "--max-steps", str(a.max_steps),
           "--train", w[0], w[1], "--val", w[2], w[3], "--test-end", w[4], "--device", dev]
    with open(LOGS / f"{mode}_seed{seed}_{w[0]}_{w[3]}.log", "a") as lf:
        return subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)


def task(mode, seed, w, a):
    name = f"{mode}_seed{seed}_{w[0]}_{w[3]}"
    if (OUT / f"{name}.json.gz").exists():
        return name, "skip"
    with _lock:
        dev = pick_device(a.device, a.max_per_gpu)
    rc = _launch(mode, seed, w, a, dev)
    if dev.startswith("cuda"):
        with _lock:
            _assigned[int(dev[5:])] -= 1
        if rc != 0 and not (OUT / f"{name}.json.gz").exists():
            # 共享机上显存被抢占导致 OOM：改在 CPU 上重跑这一段
            dev = "cpu"
            rc = _launch(mode, seed, w, a, dev)
    return name, f"rc={rc} dev={dev}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["raw_ic", "incremental", "native"])
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--max-steps", type=int, default=250_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-per-gpu", type=int, default=3)
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    tasks = [(m, s, w) for w in WINDOWS for s in SEEDS for m in a.modes]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for name, rc in ex.map(lambda t: task(*t, a), tasks):
            print(f"[{time.time()-t0:.0f}s] {name}: {rc}", flush=True)
    print("ALL DONE", flush=True)
