"""
E1 核心四格对照实验：搜索反馈 × 事后筛选。

四格设计:
  搜索反馈   | 事后按裸IC排 | 事后按增量排
  裸 IC      | ① raw/raw   | ② raw/inc
  偏秩增量   | ③ inc/raw   | ④ inc/inc

用法:
    python src/engine/run_e1.py --search-mode raw_ic --seed 42
    python src/engine/run_e1.py --search-mode incremental --seed 42

搜索阶段只跑一次（raw_ic 或 incremental），保存全部候选。
事后重排在验证阶段对全部候选用两种标准排序。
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

        # 基准因子池 (7 factors, same for both groups)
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
            "inputs": inputs, "fwd": fwd, "mask": mask,
            "base": base, "dates": dates,
        }

    print(f"训练: {len(dates_tr)}天, 验证: {len(dates_val)}天, 股票: {len(stocks)}只")
    print(f"基准池: {data['train']['base'].shape[2]} 个因子")
    return data, input_names, stocks


# 统一惩罚系数（两组相同，保证可比性）
TURNOVER_PENALTY = 0.1
PARSIMONY_PENALTY = 0.005


def run_experiment(search_mode, seed, pop_size=300, n_gen=30, max_stocks=1500,
                   train_start="20170101", train_end="20191231",
                   val_start="20200101", val_end="20201231"):
    """
    运行一次 GP 搜索，保存全部候选的试验日志。
    search_mode: 'raw_ic' 或 'incremental'（搜索时用的反馈）
    """
    set_device("cpu")
    random.seed(seed)
    np.random.seed(seed)

    print(f"\n{'='*60}")
    print(f"E1: search={search_mode}, seed={seed}, pop={pop_size}, gen={n_gen}")
    print(f"    train={train_start}~{train_end}, val={val_start}~{val_end}")
    print(f"{'='*60}")

    data, input_names, stocks = load_data(
        train_start, train_end, val_start, val_end, max_stocks=max_stocks)

    pset = build_pset(input_names)
    toolbox = setup_deap(pset, max_depth=4)

    fwd_np = data["train"]["fwd"].numpy()
    mask_np = data["train"]["mask"].numpy()
    base_np = data["train"]["base"].numpy()

    seen_hashes = {}  # hash -> (expr_str, fitness)
    trial_log = []    # 全部候选记录

    def eval_individual(individual):
        expr_str = expr_to_string(individual)
        h = hashlib.md5(expr_str.encode()).hexdigest()[:16]

        # 重复表达式：复用分数，单独记账
        if h in seen_hashes:
            cached_fit = seen_hashes[h][1]
            trial_log.append({
                "expr": expr_str, "hash": h,
                "fitness": cached_fit, "duplicate": True,
            })
            return (cached_fit,)

        func = compile_expr(individual, pset)
        fv = evaluate_expr(func, data["train"]["inputs"])
        if fv is None:
            seen_hashes[h] = (expr_str, -999.0)
            trial_log.append({
                "expr": expr_str, "hash": h,
                "fitness": -999.0, "duplicate": False, "reason": "eval_fail",
            })
            return (-999.0,)

        fv_np = fv.numpy()
        nodes = expr_node_count(individual)

        # 两种适应度都计算（用于事后交叉重排）
        fit_raw = compute_fitness_raw(
            fv_np, fwd_np, mask_np, nodes, parsimony=PARSIMONY_PENALTY)
        fit_inc = compute_fitness_incremental(
            fv_np, fwd_np, base_np, mask_np, nodes,
            turnover_penalty=TURNOVER_PENALTY, parsimony=PARSIMONY_PENALTY)

        # 搜索时用的适应度
        if search_mode == "incremental":
            fit = fit_inc
        else:
            # 裸IC组也加换手惩罚，保证惩罚一致
            to = fast_turnover(fv_np, mask_np)
            valid_to = to[np.isfinite(to)]
            mean_to = valid_to.mean() if len(valid_to) > 0 else 0
            fit = fit_raw - TURNOVER_PENALTY * mean_to

        seen_hashes[h] = (expr_str, fit)
        trial_log.append({
            "expr": expr_str, "hash": h, "nodes": nodes,
            "fitness": float(fit),
            "fitness_raw": float(fit_raw),
            "fitness_inc": float(fit_inc),
            "duplicate": False,
        })
        return (fit,)

    toolbox.register("evaluate", eval_individual)

    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(50)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", lambda x: max(x))
    stats.register("avg", lambda x: np.mean([v for v in x if v > -900]))

    t0 = time.time()
    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=n_gen,
        stats=stats, halloffame=hof, verbose=True,
    )
    elapsed = time.time() - t0

    n_unique = len(seen_hashes)
    n_dup = sum(1 for t in trial_log if t.get("duplicate"))
    print(f"\n完成: {elapsed:.1f}s, 唯一表达式 {n_unique}, 重复 {n_dup}")

    # =========================================================
    # 验证期检验 Top 因子（两种排序方式）
    # =========================================================
    fwd_val_np = data["val"]["fwd"].numpy()
    mask_val_np = data["val"]["mask"].numpy()
    base_val_np = data["val"]["base"].numpy()

    # 只对有效候选做验证
    valid_entries = [t for t in trial_log
                     if not t.get("duplicate") and t.get("fitness", -999) > -900]

    # 按两种标准分别排序
    by_raw = sorted(valid_entries, key=lambda x: x.get("fitness_raw", -999), reverse=True)
    by_inc = sorted(valid_entries, key=lambda x: x.get("fitness_inc", -999), reverse=True)

    def validate_top(entries, label, top_k=10):
        print(f"\n--- 验证: {label} Top {top_k} ---")
        results = []
        for i, entry in enumerate(entries[:top_k]):
            expr_str = entry["expr"]
            try:
                ind = gp_compile_str(expr_str, pset)
                fv_tr = evaluate_expr(ind, data["train"]["inputs"])
                fv_val = evaluate_expr(ind, data["val"]["inputs"])
                if fv_tr is None or fv_val is None:
                    continue
            except Exception:
                continue

            fv_tr_np = fv_tr.numpy()
            fv_val_np = fv_val.numpy()

            ic_tr_raw = fast_rank_ic_series(fv_tr_np, fwd_np, mask_np)
            ic_val_raw = fast_rank_ic_series(fv_val_np, fwd_val_np, mask_val_np)
            ic_tr_inc = fast_incremental_ic_series(fv_tr_np, fwd_np, base_np, mask_np)
            ic_val_inc = fast_incremental_ic_series(fv_val_np, fwd_val_np, base_val_np, mask_val_np)

            def ic_stats(ic_arr):
                v = ic_arr[np.isfinite(ic_arr)]
                if len(v) < 10:
                    return {"mean": float("nan"), "icir": float("nan"),
                            "t_nw": float("nan"), "n": 0}
                m, s = v.mean(), v.std(ddof=1)
                return {
                    "mean": float(m),
                    "icir": float(m / s) if s > 0 else 0,
                    "t_nw": float(newey_west_t(pd.Series(v))),
                    "n": int(len(v)),
                }

            r = {
                "rank": i + 1, "expr": expr_str,
                "nodes": entry.get("nodes", 0),
                "train_raw": ic_stats(ic_tr_raw),
                "val_raw": ic_stats(ic_val_raw),
                "train_inc": ic_stats(ic_tr_inc),
                "val_inc": ic_stats(ic_val_inc),
            }
            results.append(r)

            print(f"  #{i+1} raw_IC: tr={r['train_raw']['mean']:+.4f} val={r['val_raw']['mean']:+.4f}"
                  f"  inc_IC: tr={r['train_inc']['mean']:+.4f} val={r['val_inc']['mean']:+.4f}")

        return results

    def gp_compile_str(expr_str, pset):
        """从字符串重新编译表达式为可执行函数。"""
        from deap import gp as deap_gp
        tree = deap_gp.PrimitiveTree.from_string(expr_str, pset)
        func = deap_gp.compile(tree, pset)
        return func

    top_by_raw = validate_top(by_raw, f"search={search_mode}/rerank=raw", 10)
    top_by_inc = validate_top(by_inc, f"search={search_mode}/rerank=inc", 10)

    # =========================================================
    # 保存完整结果
    # =========================================================
    out_dir = Path("results/e1_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    out = {
        "search_mode": search_mode, "seed": seed,
        "train": f"{train_start}~{train_end}",
        "val": f"{val_start}~{val_end}",
        "pop_size": pop_size, "n_gen": n_gen,
        "turnover_penalty": TURNOVER_PENALTY,
        "parsimony_penalty": PARSIMONY_PENALTY,
        "n_unique_evals": n_unique,
        "n_duplicate_evals": n_dup,
        "elapsed_s": elapsed,
        "top_by_raw": top_by_raw,
        "top_by_inc": top_by_inc,
    }
    out_path = out_dir / f"{search_mode}_seed{seed}_{train_start}_{val_end}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)

    # 保存完整试验日志（压缩）
    log_path = out_dir / f"{search_mode}_seed{seed}_{train_start}_{val_end}_log.json.gz"
    import gzip
    with gzip.open(log_path, "wt") as f:
        json.dump(trial_log, f, ensure_ascii=False, default=str)

    print(f"\n结果已保存: {out_path}")
    print(f"试验日志: {log_path} ({len(trial_log)} 条)")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-mode", choices=["raw_ic", "incremental"],
                        default="raw_ic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pop-size", type=int, default=300)
    parser.add_argument("--n-gen", type=int, default=30)
    parser.add_argument("--max-stocks", type=int, default=1500)
    args = parser.parse_args()

    run_experiment(args.search_mode, args.seed, args.pop_size, args.n_gen,
                   args.max_stocks)
