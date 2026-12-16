"""
E2 假因子实验：在置换数据上运行同一套挖掘流程，测量闸门假发现率。

构造方法：对全样本期的股票标签施加一个固定随机置换 π，
将打乱后的特征与真实未来收益配对。整段历史共用同一置换。

用法:
    python src/engine/run_e2_placebo.py --n-permutations 20 --seed-start 2000
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import argparse
import hashlib
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.engine.operators import set_device, ts_delta, ts_delay, ts_mean, ts_std
from src.engine.gp_engine import (
    build_pset, setup_deap, compile_expr, evaluate_expr,
    expr_to_string, expr_node_count,
)
from src.evaluation.fast_eval import (
    fast_rank_ic_series, fast_incremental_ic_series,
    compute_fitness_incremental,
)
from src.evaluation import newey_west_t
from deap import tools, algorithms

warnings.filterwarnings("ignore")
set_device("cpu")


def run_placebo(perm_seed, gp_seed=42, pop_size=200, n_gen=20,
                max_stocks=800,
                train_start="20170101", train_end="20191231",
                val_start="20200101", val_end="20201231"):
    """单次假因子实验。"""
    random.seed(gp_seed)
    np.random.seed(gp_seed)

    print(f"\n{'='*60}")
    print(f"E2 Placebo: perm_seed={perm_seed}, gp_seed={gp_seed}")
    print(f"{'='*60}")

    # 加载数据
    panel = pd.read_parquet("data_store/processed/panel.parquet")

    train_df = panel[(panel["trade_date"] >= train_start) &
                     (panel["trade_date"] <= train_end)]

    stock_counts = train_df.groupby("ts_code")["trade_date"].count()
    top_stocks = stock_counts.nlargest(max_stocks).index.tolist()

    train_df = train_df[train_df["ts_code"].isin(top_stocks)]
    val_df = panel[(panel["trade_date"] >= val_start) &
                   (panel["trade_date"] <= val_end) &
                   (panel["ts_code"].isin(top_stocks))]

    dates_tr = sorted(train_df["trade_date"].unique())
    dates_val = sorted(val_df["trade_date"].unique())
    stocks = sorted(top_stocks)
    N = len(stocks)

    # 生成固定置换
    rng = np.random.RandomState(perm_seed)
    perm = rng.permutation(N)
    print(f"  股票: {N} 只, 置换种子: {perm_seed}")

    def to_tensor(df, col, dates):
        pivot = df.pivot(index="trade_date", columns="ts_code", values=col)
        pivot = pivot.reindex(index=dates, columns=stocks)
        return torch.tensor(pivot.values.astype(np.float32))

    input_names = ["open_adj", "high_adj", "low_adj", "close_adj",
                   "vol", "amount", "turnover_rate_f", "total_mv"]

    # 对输入特征施加置换（打乱股票列），前向收益保持不变
    data = {}
    for period, df, dates in [("train", train_df, dates_tr),
                               ("val", val_df, dates_val)]:
        inputs = {}
        for name in input_names:
            t = to_tensor(df, name, dates)
            # 施加固定置换：打乱股票维度
            t_perm = t[:, perm]
            inputs[name] = t_perm

        # 前向收益不打乱
        fwd = to_tensor(df, "fwd_ret_5d", dates)
        mask = to_tensor(df, "tradable", dates).bool() & torch.isfinite(fwd)

        # 基准池也要用打乱后的数据计算
        close = inputs["close_adj"]
        base_list = [
            inputs["total_mv"].log(),
            ts_delta(close, 5) / (ts_delay(close, 5) + 1e-10),
            ts_delta(close, 10) / (ts_delay(close, 10) + 1e-10),
            ts_delta(close, 20) / (ts_delay(close, 20) + 1e-10),
            inputs["turnover_rate_f"],
            ts_mean(inputs["turnover_rate_f"], 20),
            ts_std(ts_delta(close, 1) / (ts_delay(close, 1) + 1e-10), 20),
        ]
        base = torch.stack(base_list, dim=2)

        data[period] = {
            "inputs": inputs, "fwd": fwd, "mask": mask, "base": base,
        }

    # GP 搜索（增量适应度）
    pset = build_pset(input_names)
    toolbox = setup_deap(pset, max_depth=4)

    fwd_np = data["train"]["fwd"].numpy()
    mask_np = data["train"]["mask"].numpy()
    base_np = data["train"]["base"].numpy()

    seen = set()
    n_eval = 0

    def eval_individual(individual):
        nonlocal n_eval
        expr_str = expr_to_string(individual)
        h = hashlib.md5(expr_str.encode()).hexdigest()[:16]
        if h in seen:
            return (-999.0,)
        seen.add(h)
        n_eval += 1

        func = compile_expr(individual, pset)
        fv = evaluate_expr(func, data["train"]["inputs"])
        if fv is None:
            return (-999.0,)

        fv_np = fv.numpy()
        nodes = expr_node_count(individual)
        fit = compute_fitness_incremental(fv_np, fwd_np, base_np, mask_np, nodes)
        return (fit,)

    toolbox.register("evaluate", eval_individual)

    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(10)

    t0 = time.time()
    pop, _ = algorithms.eaSimple(
        pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=n_gen,
        halloffame=hof, verbose=False,
    )
    elapsed = time.time() - t0
    print(f"  完成: {elapsed:.1f}s, 评估{n_eval}次")

    # 验证期检验
    fwd_val_np = data["val"]["fwd"].numpy()
    mask_val_np = data["val"]["mask"].numpy()
    base_val_np = data["val"]["base"].numpy()

    n_pass_gate = 0
    top_results = []

    for i, ind in enumerate(hof[:10]):
        func = compile_expr(ind, pset)
        fv_val = evaluate_expr(func, data["val"]["inputs"])
        fv_tr = evaluate_expr(func, data["train"]["inputs"])
        if fv_val is None or fv_tr is None:
            continue

        ic_tr = fast_incremental_ic_series(fv_tr.numpy(), fwd_np, base_np, mask_np)
        ic_val = fast_incremental_ic_series(fv_val.numpy(), fwd_val_np, base_val_np, mask_val_np)

        v_tr = ic_tr[np.isfinite(ic_tr)]
        v_val = ic_val[np.isfinite(ic_val)]

        if len(v_val) < 10:
            continue

        t_nw = newey_west_t(pd.Series(v_val))
        # 闸门：t>3 且方向一致
        direction_match = (v_tr.mean() > 0 and v_val.mean() > 0) or \
                          (v_tr.mean() < 0 and v_val.mean() < 0)
        passed = (abs(t_nw) > 3) and direction_match

        if passed:
            n_pass_gate += 1

        top_results.append({
            "rank": i + 1,
            "val_inc_ic": float(v_val.mean()),
            "val_inc_t": float(t_nw),
            "passed_gate": bool(passed),
        })

    print(f"  闸门通过: {n_pass_gate}/10")

    # 保存
    out_dir = Path("results/e2")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "perm_seed": perm_seed, "gp_seed": gp_seed,
        "n_evals": n_eval, "elapsed_s": elapsed,
        "n_pass_gate": n_pass_gate,
        "top_results": top_results,
    }
    out_path = out_dir / f"placebo_perm{perm_seed}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-permutations", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=2000)
    args = parser.parse_args()

    print(f"=== E2: {args.n_permutations} 次假因子实验 ===")
    t0 = time.time()
    all_pass = []

    for i in range(args.n_permutations):
        perm_seed = args.seed_start + i
        result = run_placebo(perm_seed)
        all_pass.append(result["n_pass_gate"])
        print(f"  累计: {i+1}/{args.n_permutations}, "
              f"平均通过率: {np.mean(all_pass):.2f}/10")

    total = time.time() - t0
    print(f"\n=== E2 完成: {total:.0f}s ===")
    print(f"  假因子闸门通过率: {np.mean(all_pass):.2f} ± {np.std(all_pass):.2f} / 10")
    print(f"  最大通过数: {max(all_pass)}")


if __name__ == "__main__":
    main()
