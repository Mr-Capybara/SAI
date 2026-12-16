"""
E1 核心对比实验：裸 IC 适应度 vs 增量适应度。
在相同算子集、相同评估次数下，比较两种方法。

用法:
    python src/engine/run_e1.py --mode raw_ic --seed 42
    python src/engine/run_e1.py --mode incremental --seed 42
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
    compute_fitness_raw, compute_fitness_incremental,
    fast_turnover,
)
from src.evaluation import newey_west_t
from deap import tools, algorithms

warnings.filterwarnings("ignore")


def load_data(train_start, train_end, val_start, val_end, max_stocks=None):
    """加载面板数据，构建训练期和验证期张量。"""
    panel = pd.read_parquet("data_store/processed/panel.parquet")

    train_df = panel[(panel["trade_date"] >= train_start) &
                     (panel["trade_date"] <= train_end)]

    if max_stocks:
        stock_counts = train_df.groupby("ts_code")["trade_date"].count()
        top_stocks = stock_counts.nlargest(max_stocks).index.tolist()
        train_df = train_df[train_df["ts_code"].isin(top_stocks)]
        val_df = panel[(panel["trade_date"] >= val_start) &
                       (panel["trade_date"] <= val_end) &
                       (panel["ts_code"].isin(top_stocks))]
        stocks = sorted(top_stocks)
    else:
        all_stocks = sorted(train_df["ts_code"].unique())
        val_df = panel[(panel["trade_date"] >= val_start) &
                       (panel["trade_date"] <= val_end) &
                       (panel["ts_code"].isin(all_stocks))]
        stocks = all_stocks

    dates_tr = sorted(train_df["trade_date"].unique())
    dates_val = sorted(val_df["trade_date"].unique())

    def to_tensor(df, col, dates):
        pivot = df.pivot(index="trade_date", columns="ts_code", values=col)
        pivot = pivot.reindex(index=dates, columns=stocks)
        return torch.tensor(pivot.values.astype(np.float32))

    input_names = ["open_adj", "high_adj", "low_adj", "close_adj",
                   "vol", "amount", "turnover_rate_f", "total_mv"]

    data = {}
    for period, df, dates in [("train", train_df, dates_tr),
                               ("val", val_df, dates_val)]:
        inputs = {n: to_tensor(df, n, dates) for n in input_names}
        fwd = to_tensor(df, "fwd_ret_5d", dates)
        mask = to_tensor(df, "tradable", dates).bool() & torch.isfinite(fwd)

        # 基准因子池
        close = inputs["close_adj"]
        base_list = [
            inputs["total_mv"].log(),                              # log_mv
            ts_delta(close, 5) / (ts_delay(close, 5) + 1e-10),    # rev5
            ts_delta(close, 10) / (ts_delay(close, 10) + 1e-10),  # rev10
            ts_delta(close, 20) / (ts_delay(close, 20) + 1e-10),  # rev20
            inputs["turnover_rate_f"],                              # turnover
            ts_mean(inputs["turnover_rate_f"], 20),                # turnover_20d
            ts_std(ts_delta(close, 1) / (ts_delay(close, 1) + 1e-10), 20),  # vol_20d
        ]
        base = torch.stack(base_list, dim=2)

        data[period] = {
            "inputs": inputs,
            "fwd": fwd,
            "mask": mask,
            "base": base,
            "dates": dates,
        }

    print(f"训练: {len(dates_tr)}天, 验证: {len(dates_val)}天, 股票: {len(stocks)}只")
    print(f"基准池: {data['train']['base'].shape[2]} 个因子")
    return data, input_names, stocks


def run_experiment(mode, seed, pop_size=300, n_gen=30, max_stocks=1500,
                   train_start="20170101", train_end="20191231",
                   val_start="20200101", val_end="20201231"):
    """运行一次 GP 挖掘实验。"""
    set_device("cpu")
    random.seed(seed)
    np.random.seed(seed)

    print(f"\n{'='*60}")
    print(f"E1: mode={mode}, seed={seed}, pop={pop_size}, gen={n_gen}")
    print(f"    train={train_start}~{train_end}, val={val_start}~{val_end}")
    print(f"{'='*60}")

    data, input_names, stocks = load_data(
        train_start, train_end, val_start, val_end, max_stocks=max_stocks)

    pset = build_pset(input_names)
    toolbox = setup_deap(pset, max_depth=4)

    # 训练期 numpy
    fwd_np = data["train"]["fwd"].numpy()
    mask_np = data["train"]["mask"].numpy()
    base_np = data["train"]["base"].numpy()

    seen = set()
    trial_log = []

    def eval_individual(individual):
        expr_str = expr_to_string(individual)
        h = hashlib.md5(expr_str.encode()).hexdigest()[:16]
        if h in seen:
            return (-999.0,)
        seen.add(h)

        func = compile_expr(individual, pset)
        fv = evaluate_expr(func, data["train"]["inputs"])
        if fv is None:
            trial_log.append({"expr": expr_str, "fitness": -999.0})
            return (-999.0,)

        fv_np = fv.numpy()
        nodes = expr_node_count(individual)

        if mode == "incremental":
            fit = compute_fitness_incremental(
                fv_np, fwd_np, base_np, mask_np, nodes)
        else:
            fit = compute_fitness_raw(fv_np, fwd_np, mask_np, nodes)

        trial_log.append({"expr": expr_str, "fitness": fit})
        return (fit,)

    toolbox.register("evaluate", eval_individual)

    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(20)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", lambda x: max(x))
    stats.register("avg", lambda x: np.mean([v for v in x if v > -900]))

    t0 = time.time()
    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=n_gen,
        stats=stats, halloffame=hof, verbose=True,
    )
    elapsed = time.time() - t0

    n_unique = len(seen)
    print(f"\n完成: {elapsed:.1f}s, 评估{n_unique}次")

    # =========================================================
    # 在验证期检验 Top 因子
    # =========================================================
    print(f"\n--- 验证期检验 (Top 10) ---")
    fwd_val_np = data["val"]["fwd"].numpy()
    mask_val_np = data["val"]["mask"].numpy()
    base_val_np = data["val"]["base"].numpy()

    results = []
    for i, ind in enumerate(hof[:10]):
        func = compile_expr(ind, pset)
        fv_tr = evaluate_expr(func, data["train"]["inputs"])
        fv_val = evaluate_expr(func, data["val"]["inputs"])

        if fv_tr is None or fv_val is None:
            continue

        fv_tr_np = fv_tr.numpy()
        fv_val_np = fv_val.numpy()

        # 训练期裸 IC
        ic_tr_raw = fast_rank_ic_series(fv_tr_np, fwd_np, mask_np)
        # 验证期裸 IC
        ic_val_raw = fast_rank_ic_series(fv_val_np, fwd_val_np, mask_val_np)
        # 训练期增量 IC
        ic_tr_inc = fast_incremental_ic_series(fv_tr_np, fwd_np, base_np, mask_np)
        # 验证期增量 IC
        ic_val_inc = fast_incremental_ic_series(fv_val_np, fwd_val_np, base_val_np, mask_val_np)

        def ic_stats(ic_arr):
            v = ic_arr[np.isfinite(ic_arr)]
            if len(v) < 10:
                return {"mean": np.nan, "icir": np.nan, "t_nw": np.nan, "n": 0}
            m, s = v.mean(), v.std(ddof=1)
            return {
                "mean": m,
                "icir": m / s if s > 0 else 0,
                "t_nw": newey_west_t(pd.Series(v)),
                "n": len(v),
            }

        r = {
            "rank": i + 1,
            "expr": expr_to_string(ind),
            "nodes": expr_node_count(ind),
            "fitness": ind.fitness.values[0],
            "train_raw": ic_stats(ic_tr_raw),
            "val_raw": ic_stats(ic_val_raw),
            "train_inc": ic_stats(ic_tr_inc),
            "val_inc": ic_stats(ic_val_inc),
        }
        results.append(r)

        print(f"  #{i+1} nodes={r['nodes']} fit={r['fitness']:.3f}")
        print(f"    raw  IC: train={r['train_raw']['mean']:+.4f} val={r['val_raw']['mean']:+.4f}")
        print(f"    inc  IC: train={r['train_inc']['mean']:+.4f} val={r['val_inc']['mean']:+.4f} t_nw={r['val_inc']['t_nw']:+.2f}")

    # 保存
    out_dir = Path("results/e1")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "mode": mode, "seed": seed,
        "train": f"{train_start}~{train_end}",
        "val": f"{val_start}~{val_end}",
        "n_unique_evals": n_unique,
        "elapsed_s": elapsed,
        "top_factors": results,
    }
    out_path = out_dir / f"{mode}_seed{seed}_{train_start}_{val_end}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n结果已保存: {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["raw_ic", "incremental"], default="raw_ic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pop-size", type=int, default=300)
    parser.add_argument("--n-gen", type=int, default=30)
    parser.add_argument("--max-stocks", type=int, default=1500)
    args = parser.parse_args()

    run_experiment(args.mode, args.seed, args.pop_size, args.n_gen,
                   args.max_stocks)
