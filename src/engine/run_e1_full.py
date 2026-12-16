"""
E1 完整版：多种子 × 多滚动窗口，裸 IC vs 增量。
使用多进程并行。

用法:
    python src/engine/run_e1_full.py
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# 滚动窗口设置：训练3年，验证1年
WINDOWS = [
    ("20150101", "20171231", "20180101", "20181231"),
    ("20160101", "20181231", "20190101", "20191231"),
    ("20170101", "20191231", "20200101", "20201231"),
    ("20180101", "20201231", "20210101", "20211231"),
    ("20190101", "20211231", "20220101", "20221231"),
    ("20200101", "20221231", "20230101", "20231231"),
    ("20210101", "20231231", "20240101", "20241231"),
]

SEEDS = [42, 123, 456, 789, 1024]
MODES = ["raw_ic", "incremental"]
POP_SIZE = 200
N_GEN = 20
MAX_STOCKS = 800


def run_one(mode, seed, train_start, train_end, val_start, val_end):
    """单次实验（在子进程中运行）。"""
    import warnings
    warnings.filterwarnings("ignore")

    from src.engine.run_e1 import run_experiment
    try:
        result = run_experiment(
            mode=mode, seed=seed,
            pop_size=POP_SIZE, n_gen=N_GEN, max_stocks=MAX_STOCKS,
            train_start=train_start, train_end=train_end,
            val_start=val_start, val_end=val_end,
        )
        return {"status": "ok", "mode": mode, "seed": seed,
                "window": f"{train_start}~{val_end}"}
    except Exception as e:
        return {"status": "error", "mode": mode, "seed": seed,
                "window": f"{train_start}~{val_end}", "error": str(e)}


def main():
    total = len(MODES) * len(SEEDS) * len(WINDOWS)
    print(f"=== E1 完整实验 ===")
    print(f"  模式: {MODES}")
    print(f"  种子: {SEEDS}")
    print(f"  窗口: {len(WINDOWS)} 个")
    print(f"  总计: {total} 次实验")
    print(f"  参数: pop={POP_SIZE}, gen={N_GEN}, stocks={MAX_STOCKS}")

    Path("results/e1").mkdir(parents=True, exist_ok=True)

    tasks = []
    for mode in MODES:
        for seed in SEEDS:
            for tr_s, tr_e, v_s, v_e in WINDOWS:
                tasks.append((mode, seed, tr_s, tr_e, v_s, v_e))

    # 顺序执行（多进程在DEAP+全局状态下有问题，改用串行）
    t0 = time.time()
    done = 0
    errors = 0

    for task in tasks:
        mode, seed, tr_s, tr_e, v_s, v_e = task
        # 检查是否已有结果
        out_path = Path(f"results/e1/{mode}_seed{seed}_{tr_s}_{v_e}.json")
        if out_path.exists():
            print(f"  跳过 (已存在): {out_path.name}")
            done += 1
            continue

        result = run_one(*task)
        done += 1
        if result["status"] == "error":
            errors += 1
            print(f"  [ERROR] {result['window']} {mode} seed{seed}: {result['error']}")

        elapsed = time.time() - t0
        avg = elapsed / done
        remaining = avg * (total - done)
        print(f"  进度: {done}/{total}, 已用 {elapsed:.0f}s, 预计还需 {remaining:.0f}s")

    total_time = time.time() - t0
    print(f"\n=== E1 完成: {total_time:.0f}s, 错误 {errors}/{total} ===")

    # 汇总结果
    summarize()


def summarize():
    """汇总所有 E1 结果。"""
    import numpy as np
    results_dir = Path("results/e1")
    all_results = []

    for f in sorted(results_dir.glob("*.json")):
        with open(f) as fh:
            data = json.load(fh)
        mode = data["mode"]
        for factor in data.get("top_factors", [])[:5]:  # Top 5
            all_results.append({
                "mode": mode,
                "seed": data["seed"],
                "window": data["val"],
                "rank": factor["rank"],
                "val_raw_ic": factor["val_raw"]["mean"],
                "val_inc_ic": factor["val_inc"]["mean"],
                "val_inc_t": factor["val_inc"]["t_nw"],
            })

    if not all_results:
        print("  无结果可汇总")
        return

    import pandas as pd
    df = pd.DataFrame(all_results)

    print("\n=== E1 汇总（Top1 因子）===")
    top1 = df[df["rank"] == 1]
    for mode in ["raw_ic", "incremental"]:
        sub = top1[top1["mode"] == mode]
        if len(sub) == 0:
            continue
        print(f"\n  {mode}:")
        print(f"    验证期裸 IC:   mean={sub['val_raw_ic'].mean():+.4f} ± {sub['val_raw_ic'].std():.4f}")
        print(f"    验证期增量 IC: mean={sub['val_inc_ic'].mean():+.4f} ± {sub['val_inc_ic'].std():.4f}")
        print(f"    验证期增量 t:  mean={sub['val_inc_t'].mean():+.2f} ± {sub['val_inc_t'].std():.2f}")
        print(f"    增量 t > 3 比例: {(sub['val_inc_t'] > 3).mean():.1%}")

    summary_path = results_dir / "e1_summary.csv"
    df.to_csv(summary_path, index=False)
    print(f"\n  汇总已保存: {summary_path}")


if __name__ == "__main__":
    main()
