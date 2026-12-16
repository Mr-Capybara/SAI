"""
GP 挖掘主流程：加载数据 → 构建表达式空间 → 进化搜索 → 闸门筛选。

用法：
    python src/engine/run_mining.py --config configs/default.json
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
from deap import tools

from src.engine.gp_engine import (
    build_pset, setup_deap, compile_expr, evaluate_expr,
    expr_to_string, expr_node_count,
    fitness_raw_ic, fitness_incremental,
)
from src.engine.operators import set_device
from src.evaluation import newey_west_t


@dataclass
class MiningConfig:
    """挖掘配置。"""
    # 数据
    panel_path: str = "data_store/processed/panel.parquet"
    # 时间切分
    train_start: str = "20150101"
    train_end: str = "20181231"
    val_start: str = "20190101"
    val_end: str = "20191231"
    # GP 参数
    pop_size: int = 500
    n_gen: int = 50
    max_depth: int = 4
    cxpb: float = 0.7      # 交叉概率
    mutpb: float = 0.2     # 变异概率
    # 适应度
    fitness_mode: str = "incremental"  # "raw_ic" 或 "incremental"
    turnover_penalty: float = 0.1
    parsimony_penalty: float = 0.005
    # 闸门
    gate_t_threshold: float = 3.0
    gate_max_turnover: float = 0.6
    # 硬件
    device: str = "cuda:2"
    seed: int = 42
    # 输出
    output_dir: str = "results"


@dataclass
class TrialLog:
    """记录每次评估（用于多重检验记账）。"""
    expressions: list = field(default_factory=list)
    fitness_values: list = field(default_factory=list)
    n_total: int = 0
    n_unique: int = 0

    def add(self, expr_str: str, fitness: float):
        self.expressions.append(expr_str)
        self.fitness_values.append(fitness)
        self.n_total += 1

    def finalize(self):
        self.n_unique = len(set(self.expressions))


def load_panel_tensors(config: MiningConfig):
    """
    加载面板数据，转为 GPU 张量。

    返回：
        inputs: dict[str, Tensor]  输入特征
        forward_ret: Tensor        未来 5 日收益
        mask: Tensor               可交易掩码
        base_factors: Tensor       基准因子池 (T, N, K)
        dates: array               日期数组
        stocks: array              股票代码数组
    """
    import pandas as pd

    panel_path = Path(config.panel_path)
    print(f"加载面板: {panel_path}")
    df = pd.read_parquet(panel_path)

    # 筛选训练期
    df_train = df[
        (df["trade_date"] >= config.train_start)
        & (df["trade_date"] <= config.train_end)
    ].copy()

    dates = sorted(df_train["trade_date"].unique())
    stocks = sorted(df_train["ts_code"].unique())
    date_idx = {d: i for i, d in enumerate(dates)}
    stock_idx = {s: i for i, s in enumerate(stocks)}
    T, N = len(dates), len(stocks)

    print(f"  训练期: {dates[0]} ~ {dates[-1]}, {T} 天, {N} 只股票")

    def to_panel(col_name):
        """把长表转成 (T, N) 矩阵。"""
        mat = np.full((T, N), np.nan)
        for _, row in df_train.iterrows():
            t = date_idx.get(row["trade_date"])
            s = stock_idx.get(row["ts_code"])
            if t is not None and s is not None:
                mat[t, s] = row[col_name]
        return mat

    # 这里用 pivot 更快
    def to_panel_fast(col_name):
        pivot = df_train.pivot(index="trade_date", columns="ts_code", values=col_name)
        pivot = pivot.reindex(index=dates, columns=stocks)
        return pivot.values.astype(np.float32)

    device = config.device
    print(f"  构建输入张量 (device={device}) ...")

    input_names = ["open_adj", "high_adj", "low_adj", "close_adj", "vol", "amount",
                   "turnover_rate_f", "total_mv"]
    inputs = {}
    for name in input_names:
        if name in df_train.columns:
            mat = to_panel_fast(name)
            inputs[name] = torch.tensor(mat, dtype=torch.float32, device=device)
            print(f"    {name}: finite {np.isfinite(mat).mean():.2%}")

    # 未来 5 日收益（需要提前在 build_panel 中计算，这里先占位）
    if "fwd_ret_5d" in df_train.columns:
        fwd = to_panel_fast("fwd_ret_5d")
    else:
        # 临时用 close_adj 的 5 日收益
        close = to_panel_fast("close_adj")
        fwd = np.full_like(close, np.nan)
        fwd[:-5] = close[5:] / close[:-5] - 1
        print("  [注意] fwd_ret_5d 不存在，用 close 5 日收益代替")

    forward_ret = torch.tensor(fwd, dtype=torch.float32, device=device)

    # 掩码
    mask_mat = to_panel_fast("tradable") if "tradable" in df_train.columns else None
    if mask_mat is not None:
        mask = torch.tensor(mask_mat, dtype=torch.bool, device=device)
    else:
        mask = torch.isfinite(forward_ret)

    # 基准因子池（暂用简单因子，后续从 src/factors 加载）
    base_list = []
    # 市值对数
    if "total_mv" in inputs:
        base_list.append(inputs["total_mv"].log())
    # 20 日反转
    close_t = inputs.get("close_adj")
    if close_t is not None:
        from src.engine.operators import ts_delta
        rev20 = ts_delta(close_t, 20) / (close_t + 1e-10)
        base_list.append(rev20)
    # 换手率
    if "turnover_rate_f" in inputs:
        base_list.append(inputs["turnover_rate_f"])

    if base_list:
        base_factors = torch.stack(base_list, dim=2)  # (T, N, K)
    else:
        base_factors = torch.zeros(T, N, 1, device=device)

    print(f"  基准因子池: {base_factors.shape[2]} 个因子")

    return inputs, forward_ret, mask, base_factors, np.array(dates), np.array(stocks)


def run_mining(config: MiningConfig):
    """执行一轮 GP 挖掘。"""
    set_device(config.device)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # 1. 加载数据
    inputs, forward_ret, mask, base_factors, dates, stocks = load_panel_tensors(config)
    input_names = list(inputs.keys())

    # 2. 构建 DEAP
    pset = build_pset(input_names)
    toolbox = setup_deap(pset, max_depth=config.max_depth)

    # 3. 适应度评估
    trial_log = TrialLog()
    seen_hashes = set()

    def eval_individual(individual):
        expr_str = expr_to_string(individual)
        h = hashlib.md5(expr_str.encode()).hexdigest()[:16]

        # 去重
        if h in seen_hashes:
            return (-999.0,)
        seen_hashes.add(h)

        func = compile_expr(individual, pset)
        factor_vals = evaluate_expr(func, inputs)
        if factor_vals is None:
            trial_log.add(expr_str, -999.0)
            return (-999.0,)

        node_count = expr_node_count(individual)

        if config.fitness_mode == "incremental":
            fit = fitness_incremental(
                factor_vals, forward_ret, mask, base_factors,
                turnover_penalty=config.turnover_penalty,
                parsimony_penalty=config.parsimony_penalty,
                node_count=node_count,
            )
        else:
            fit = fitness_raw_ic(factor_vals, forward_ret, mask)
            # parsimony 惩罚也可加到 raw_ic 上
            fit -= config.parsimony_penalty * node_count

        trial_log.add(expr_str, fit)
        return (fit,)

    toolbox.register("evaluate", eval_individual)

    # 4. 进化
    pop = toolbox.population(n=config.pop_size)
    hof = tools.HallOfFame(20)
    stats_fit = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats_fit.register("max", np.max)
    stats_fit.register("avg", np.mean)
    stats_fit.register("std", np.std)

    print(f"\n=== 开始进化: {config.n_gen} 代, 种群 {config.pop_size} ===")
    t0 = time.time()

    pop, logbook = algorithms.eaSimple(
        pop, toolbox,
        cxpb=config.cxpb,
        mutpb=config.mutpb,
        ngen=config.n_gen,
        stats=stats_fit,
        halloffame=hof,
        verbose=True,
    )

    elapsed = time.time() - t0
    trial_log.finalize()

    print(f"\n=== 进化完成: {elapsed:.1f}s ===")
    print(f"  总评估次数: {trial_log.n_total}")
    print(f"  去重后: {trial_log.n_unique}")
    print(f"  最优适应度: {hof[0].fitness.values[0]:.4f}")
    print(f"  最优表达式: {expr_to_string(hof[0])}")

    # 5. 保存结果
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "config": asdict(config),
        "trial_count_total": trial_log.n_total,
        "trial_count_unique": trial_log.n_unique,
        "elapsed_seconds": elapsed,
        "top_expressions": [],
    }

    for ind in hof:
        results["top_expressions"].append({
            "expr": expr_to_string(ind),
            "fitness": ind.fitness.values[0],
            "nodes": expr_node_count(ind),
        })

    out_path = out_dir / f"mining_{config.fitness_mode}_seed{config.seed}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  结果已保存: {out_path}")

    return results, hof, trial_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--fitness", choices=["raw_ic", "incremental"],
                        default="incremental")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:2")
    parser.add_argument("--pop-size", type=int, default=500)
    parser.add_argument("--n-gen", type=int, default=50)
    args = parser.parse_args()

    config = MiningConfig(
        fitness_mode=args.fitness,
        seed=args.seed,
        device=args.device,
        pop_size=args.pop_size,
        n_gen=args.n_gen,
    )

    if args.config:
        with open(args.config) as f:
            overrides = json.load(f)
        for k, v in overrides.items():
            if hasattr(config, k):
                setattr(config, k, v)

    run_mining(config)


if __name__ == "__main__":
    main()
