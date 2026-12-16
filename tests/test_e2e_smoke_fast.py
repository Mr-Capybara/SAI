"""
快速端到端试跑：缩小股票池 + 向量化IC计算。
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import numpy as np
import pandas as pd
import torch
import time
import hashlib
import random
import warnings
warnings.filterwarnings("ignore")

from src.engine.operators import set_device, ts_delta, ts_delay
from src.engine.gp_engine import (
    build_pset, setup_deap, compile_expr, evaluate_expr,
    expr_to_string, expr_node_count,
)
from deap import tools, algorithms

set_device("cpu")

def fast_rank_ic(factor, ret, mask):
    """向量化 Rank IC：一次算所有天。factor/ret/mask 均为 (T,N) numpy。"""
    T, N = factor.shape
    ics = np.full(T, np.nan)
    for t in range(T):
        valid = mask[t] & np.isfinite(factor[t]) & np.isfinite(ret[t])
        idx = np.where(valid)[0]
        if len(idx) < 30:
            continue
        f = factor[t, idx]
        r = ret[t, idx]
        # 用 argsort 的 argsort 算 rank，比 scipy 快很多
        f_rank = np.empty_like(f); f_rank[f.argsort()] = np.arange(len(f), dtype=np.float64)
        r_rank = np.empty_like(r); r_rank[r.argsort()] = np.arange(len(r), dtype=np.float64)
        n = len(f)
        f_rank -= f_rank.mean()
        r_rank -= r_rank.mean()
        denom = np.sqrt((f_rank**2).sum() * (r_rank**2).sum())
        if denom > 0:
            ics[t] = (f_rank * r_rank).sum() / denom
    return ics

# =========================================================
# 1. 加载数据 - 只取500只活跃股票
# =========================================================
print("=== 加载数据 ===")
panel = pd.read_parquet("data_store/processed/panel.parquet")

# 训练期
train_df = panel[(panel["trade_date"] >= "20200101") & (panel["trade_date"] <= "20211231")]

# 选最活跃的500只股票（按交易天数排序）
stock_counts = train_df.groupby("ts_code")["trade_date"].count()
top_stocks = stock_counts.nlargest(500).index.tolist()

train_df = panel[(panel["trade_date"] >= "20200101") & (panel["trade_date"] <= "20211231") & (panel["ts_code"].isin(top_stocks))]
val_df = panel[(panel["trade_date"] >= "20220101") & (panel["trade_date"] <= "20221231") & (panel["ts_code"].isin(top_stocks))]

dates_tr = sorted(train_df["trade_date"].unique())
dates_val = sorted(val_df["trade_date"].unique())
stocks = sorted(top_stocks)
T_tr, T_val, N = len(dates_tr), len(dates_val), len(stocks)
print(f"  训练: {T_tr}天, 验证: {T_val}天, 股票: {N}只")

def to_tensor(df, col, dates, stocks):
    pivot = df.pivot(index="trade_date", columns="ts_code", values=col)
    pivot = pivot.reindex(index=dates, columns=stocks)
    return torch.tensor(pivot.values.astype(np.float32))

input_names = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]
inputs_tr = {n: to_tensor(train_df, n, dates_tr, stocks) for n in input_names}
fwd_tr = to_tensor(train_df, "fwd_ret_5d", dates_tr, stocks)
mask_tr = to_tensor(train_df, "tradable", dates_tr, stocks).bool() & torch.isfinite(fwd_tr)

# numpy 版本用于 IC 计算
fwd_tr_np = fwd_tr.numpy()
mask_tr_np = mask_tr.numpy()

print(f"  数据加载完成")

# =========================================================
# 2. GP 引擎
# =========================================================
print("\n=== GP 搜索 ===")
pset = build_pset(input_names)
toolbox = setup_deap(pset, max_depth=4)

seen = set()
n_eval = 0

def eval_individual(individual):
    global n_eval
    expr_str = expr_to_string(individual)
    h = hashlib.md5(expr_str.encode()).hexdigest()[:16]
    if h in seen:
        return (-999.0,)
    seen.add(h)
    n_eval += 1

    func = compile_expr(individual, pset)
    fv = evaluate_expr(func, inputs_tr)
    if fv is None:
        return (-999.0,)

    fv_np = fv.numpy()
    ics = fast_rank_ic(fv_np, fwd_tr_np, mask_tr_np)
    valid_ics = ics[np.isfinite(ics)]
    if len(valid_ics) < 20:
        return (-999.0,)

    mean_ic = valid_ics.mean()
    std_ic = valid_ics.std(ddof=1)
    if std_ic < 1e-10:
        return (-999.0,)
    icir = mean_ic / std_ic
    fitness = icir - 0.005 * expr_node_count(individual)
    return (fitness,)

toolbox.register("evaluate", eval_individual)

random.seed(42)
np.random.seed(42)

pop = toolbox.population(n=200)
hof = tools.HallOfFame(10)
stats = tools.Statistics(lambda ind: ind.fitness.values[0])
stats.register("max", lambda x: max(v for v in x))
stats.register("avg", lambda x: np.mean([v for v in x if v > -900]))

t0 = time.time()
pop, logbook = algorithms.eaSimple(
    pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=20,
    stats=stats, halloffame=hof, verbose=True,
)
elapsed = time.time() - t0

print(f"\n=== 完成: {elapsed:.1f}s, 评估{n_eval}次 ===")

# =========================================================
# 3. 验证期检验
# =========================================================
print("\n=== Top 5 因子 & 验证期 ===")
inputs_val = {n: to_tensor(val_df, n, dates_val, stocks) for n in input_names}
fwd_val = to_tensor(val_df, "fwd_ret_5d", dates_val, stocks)
mask_val = to_tensor(val_df, "tradable", dates_val, stocks).bool() & torch.isfinite(fwd_val)
fwd_val_np = fwd_val.numpy()
mask_val_np = mask_val.numpy()

for i, ind in enumerate(hof[:5]):
    expr_str = expr_to_string(ind)
    func = compile_expr(ind, pset)

    fv_tr = evaluate_expr(func, inputs_tr)
    fv_val = evaluate_expr(func, inputs_val)

    if fv_tr is not None and fv_val is not None:
        ic_tr = fast_rank_ic(fv_tr.numpy(), fwd_tr_np, mask_tr_np)
        ic_val = fast_rank_ic(fv_val.numpy(), fwd_val_np, mask_val_np)
        v_tr = ic_tr[np.isfinite(ic_tr)]
        v_val = ic_val[np.isfinite(ic_val)]
        print(f"  Top{i+1} (nodes={expr_node_count(ind)}):")
        print(f"    expr: {expr_str[:80]}")
        print(f"    训练 IC={v_tr.mean():+.4f} ICIR={v_tr.mean()/v_tr.std():+.3f}")
        print(f"    验证 IC={v_val.mean():+.4f} ICIR={v_val.mean()/v_val.std():+.3f}")
    else:
        print(f"  Top{i+1}: 计算失败")

print("\n=== 端到端试跑完成 ===")
