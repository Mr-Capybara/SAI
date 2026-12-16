"""
端到端试跑：在小窗口上跑通 GP 引擎，确认逻辑正确。
使用 2020-2021 训练、2022 验证，CPU 运行，小种群。
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import numpy as np
import pandas as pd
import torch
import time

from src.engine.operators import set_device
from src.engine.gp_engine import (
    build_pset, setup_deap, compile_expr, evaluate_expr,
    expr_to_string, expr_node_count,
    fitness_raw_ic, fitness_incremental,
)
from src.evaluation import rank_ic_series, ic_summary, newey_west_t
from deap import tools, algorithms

set_device("cpu")

# =========================================================
# 1. 加载数据（小窗口）
# =========================================================
print("=== 加载数据 ===")
panel = pd.read_parquet("data_store/processed/panel.parquet")

train_mask = (panel["trade_date"] >= "20200101") & (panel["trade_date"] <= "20211231")
val_mask = (panel["trade_date"] >= "20220101") & (panel["trade_date"] <= "20221231")

df_train = panel[train_mask]
df_val = panel[val_mask]

dates_train = sorted(df_train["trade_date"].unique())
dates_val = sorted(df_val["trade_date"].unique())
# 用训练期和验证期的并集股票
all_stocks = sorted(set(df_train["ts_code"].unique()) | set(df_val["ts_code"].unique()))

T_tr, T_val, N = len(dates_train), len(dates_val), len(all_stocks)
print(f"  训练: {dates_train[0]}~{dates_train[-1]}, {T_tr}天")
print(f"  验证: {dates_val[0]}~{dates_val[-1]}, {T_val}天")
print(f"  股票: {N} 只")

def to_tensor(df, col, dates, stocks):
    pivot = df.pivot(index="trade_date", columns="ts_code", values=col)
    pivot = pivot.reindex(index=dates, columns=stocks)
    return torch.tensor(pivot.values.astype(np.float32))

# 训练期张量
input_names = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]
inputs_train = {}
for name in input_names:
    inputs_train[name] = to_tensor(df_train, name, dates_train, all_stocks)
    fin = torch.isfinite(inputs_train[name]).float().mean().item()
    print(f"  {name}: finite={fin:.1%}")

fwd_ret_train = to_tensor(df_train, "fwd_ret_5d", dates_train, all_stocks)
mask_train = to_tensor(df_train, "tradable", dates_train, all_stocks).bool()
# 把 NaN 位置也设为 False
mask_train = mask_train & torch.isfinite(fwd_ret_train)

# 简单基准池：log_mv, 20日反转, 换手率
from src.engine.operators import ts_delta, ts_delay
close = inputs_train["close_adj"]
log_mv = inputs_train["total_mv"].log()
rev20 = ts_delta(close, 20) / (ts_delay(close, 20) + 1e-10)
to_rate = inputs_train["turnover_rate_f"]

base_train = torch.stack([log_mv, rev20, to_rate], dim=2)
print(f"  基准池: {base_train.shape[2]} 个因子")

# =========================================================
# 2. 构建 DEAP
# =========================================================
print("\n=== 构建 GP ===")
pset = build_pset(input_names)
toolbox = setup_deap(pset, max_depth=4)

# =========================================================
# 3. 试跑：小种群、少代数
# =========================================================
import hashlib
from dataclasses import dataclass, field

seen = set()
n_eval = 0
n_valid = 0

def eval_individual(individual):
    global n_eval, n_valid, seen
    expr_str = expr_to_string(individual)
    h = hashlib.md5(expr_str.encode()).hexdigest()[:16]
    if h in seen:
        return (-999.0,)
    seen.add(h)
    n_eval += 1

    func = compile_expr(individual, pset)
    factor_vals = evaluate_expr(func, inputs_train)
    if factor_vals is None:
        return (-999.0,)

    n_valid += 1
    node_count = expr_node_count(individual)

    # 裸 IC 适应度
    fit = fitness_raw_ic(factor_vals, fwd_ret_train, mask_train)
    fit -= 0.005 * node_count
    return (fit,)

toolbox.register("evaluate", eval_individual)

print("  种群=100, 代数=10")
np.random.seed(42)
import random; random.seed(42)

pop = toolbox.population(n=100)
hof = tools.HallOfFame(5)
stats = tools.Statistics(lambda ind: ind.fitness.values[0])
stats.register("max", np.max)
stats.register("avg", lambda x: np.mean([v for v in x if v > -900]))

t0 = time.time()
pop, logbook = algorithms.eaSimple(
    pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=10,
    stats=stats, halloffame=hof, verbose=True,
)
elapsed = time.time() - t0

print(f"\n=== 完成: {elapsed:.1f}s, 评估{n_eval}次, 有效{n_valid}次 ===")
print(f"  最优适应度: {hof[0].fitness.values[0]:.4f}")
print(f"  最优表达式: {expr_to_string(hof[0])}")
print(f"  节点数: {expr_node_count(hof[0])}")

# =========================================================
# 4. 在验证期上检验最优因子
# =========================================================
print("\n=== 验证期检验 ===")
inputs_val = {}
for name in input_names:
    inputs_val[name] = to_tensor(df_val, name, dates_val, all_stocks)

fwd_ret_val = to_tensor(df_val, "fwd_ret_5d", dates_val, all_stocks)
mask_val = to_tensor(df_val, "tradable", dates_val, all_stocks).bool()
mask_val = mask_val & torch.isfinite(fwd_ret_val)

for i, ind in enumerate(hof[:3]):
    func = compile_expr(ind, pset)
    fv_train = evaluate_expr(func, inputs_train)
    fv_val = evaluate_expr(func, inputs_val)

    if fv_val is not None:
        # 训练期 IC
        ic_tr = rank_ic_series(
            pd.DataFrame(fv_train.numpy(), index=dates_train, columns=all_stocks),
            pd.DataFrame(fwd_ret_train.numpy(), index=dates_train, columns=all_stocks),
            pd.DataFrame(mask_train.numpy(), index=dates_train, columns=all_stocks),
        )
        s_tr = ic_summary(ic_tr)

        # 验证期 IC
        ic_val = rank_ic_series(
            pd.DataFrame(fv_val.numpy(), index=dates_val, columns=all_stocks),
            pd.DataFrame(fwd_ret_val.numpy(), index=dates_val, columns=all_stocks),
            pd.DataFrame(mask_val.numpy(), index=dates_val, columns=all_stocks),
        )
        s_val = ic_summary(ic_val)

        print(f"  Top{i+1}: {expr_to_string(ind)}")
        print(f"    训练 IC={s_tr['mean']:+.4f} ICIR={s_tr['icir']:+.3f}")
        print(f"    验证 IC={s_val['mean']:+.4f} ICIR={s_val['icir']:+.3f}")
    else:
        print(f"  Top{i+1}: 验证期计算失败")

print("\n=== 端到端试跑完成 ===")
