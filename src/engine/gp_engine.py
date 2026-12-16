"""
基于 DEAP 的遗传规划引擎。

表达式树由 DEAP 管理（交叉、变异、选择），
计算由 src/engine/operators.py 在 GPU 上执行。
"""

import random
import operator
from functools import partial
from typing import Callable

import numpy as np
import torch
from deap import gp, creator, base, tools, algorithms

from src.engine.operators import (
    op_add, op_sub, op_mul, op_div, op_abs, op_log, op_sign, op_neg,
    ts_mean, ts_std, ts_delta, ts_delay, ts_rank, ts_max, ts_min, ts_corr,
    cs_rank, cs_zscore, cs_scale,
)

# =========================================================================
# 类型系统
# =========================================================================
# 两种类型：Tensor（面板数据）和 Window（时序窗口参数）


class TensorType:
    pass


class WindowType:
    pass


# =========================================================================
# 构建 PrimitiveSetTyped
# =========================================================================

def build_pset(input_names: list[str]) -> gp.PrimitiveSetTyped:
    """
    构建带类型的原语集合。

    input_names: 输入特征名列表，如 ["open", "high", "low", "close", "vol", "amount"]
    """
    pset = gp.PrimitiveSetTyped(
        "alpha",
        [TensorType] * len(input_names),  # 输入类型
        TensorType,                        # 输出类型
    )

    # 重命名输入参数
    for i, name in enumerate(input_names):
        pset.renameArguments(**{f"ARG{i}": name})

    # --- 数学算子（二元）---
    pset.addPrimitive(op_add, [TensorType, TensorType], TensorType, name="Add")
    pset.addPrimitive(op_sub, [TensorType, TensorType], TensorType, name="Sub")
    pset.addPrimitive(op_mul, [TensorType, TensorType], TensorType, name="Mul")
    pset.addPrimitive(op_div, [TensorType, TensorType], TensorType, name="Div")

    # --- 数学算子（一元）---
    pset.addPrimitive(op_abs, [TensorType], TensorType, name="Abs")
    pset.addPrimitive(op_log, [TensorType], TensorType, name="Log")
    pset.addPrimitive(op_sign, [TensorType], TensorType, name="Sign")
    pset.addPrimitive(op_neg, [TensorType], TensorType, name="Neg")

    # --- 时序算子（需要 window 参数）---
    # 包装成 (Tensor, Window) -> Tensor 的形式
    for name, func in [
        ("TsMean", ts_mean), ("TsStd", ts_std),
        ("TsDelta", ts_delta), ("TsDelay", ts_delay),
        ("TsRank", ts_rank), ("TsMax", ts_max), ("TsMin", ts_min),
    ]:
        pset.addPrimitive(func, [TensorType, WindowType], TensorType, name=name)

    # ts_corr 需要两个 Tensor 和一个 Window
    pset.addPrimitive(ts_corr, [TensorType, TensorType, WindowType],
                      TensorType, name="TsCorr")

    # --- 截面算子 ---
    pset.addPrimitive(cs_rank, [TensorType], TensorType, name="CsRank")
    pset.addPrimitive(cs_zscore, [TensorType], TensorType, name="CsZscore")
    pset.addPrimitive(cs_scale, [TensorType], TensorType, name="CsScale")

    # --- 窗口常量 ---
    for w in [5, 10, 20, 40, 60]:
        pset.addTerminal(w, WindowType, name=f"W{w}")

    # WindowType 需要一个恒等原语，否则树生成器在内部节点要求 WindowType 时会崩溃
    def _window_id(w):
        return w
    pset.addPrimitive(_window_id, [WindowType], WindowType, name="WId")

    return pset


# =========================================================================
# 表达式编译和计算
# =========================================================================

def compile_expr(individual, pset: gp.PrimitiveSetTyped) -> Callable:
    """将 DEAP 个体编译为可调用函数。"""
    return gp.compile(individual, pset)


def evaluate_expr(func: Callable, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """
    执行编译后的表达式。

    inputs: {"open": tensor, "high": tensor, ...}
    返回 (T, N) 的因子值张量。
    """
    try:
        result = func(**inputs)
    except Exception:
        return None

    if not isinstance(result, torch.Tensor):
        return None

    # 检查输出合法性
    if result.ndim != 2:
        return None

    finite_ratio = torch.isfinite(result).float().mean().item()
    if finite_ratio < 0.1:
        return None

    return result


def expr_to_string(individual) -> str:
    """把 DEAP 个体转为可读的表达式字符串。"""
    return str(individual)


def expr_node_count(individual) -> int:
    """表达式的节点数（用于 parsimony 惩罚）。"""
    return len(individual)


# =========================================================================
# DEAP 进化框架
# =========================================================================

def setup_deap(pset: gp.PrimitiveSetTyped, max_depth: int = 4):
    """配置 DEAP 的 creator 和 toolbox。"""
    # 避免重复创建
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", gp.PrimitiveTree,
                        fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset,
                     min_=1, max_=max_depth)
    toolbox.register("individual", tools.initIterate,
                     creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat,
                     list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    # 遗传操作
    toolbox.register("mate", gp.cxOnePointLeafBiased, termpb=0.1)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr, pset=pset)
    toolbox.register("select", tools.selTournament, tournsize=3)

    # 深度限制装饰器
    toolbox.decorate("mate", gp.staticLimit(
        key=operator.attrgetter("height"), max_value=max_depth + 1))
    toolbox.decorate("mutate", gp.staticLimit(
        key=operator.attrgetter("height"), max_value=max_depth + 1))

    return toolbox


# =========================================================================
# 适应度函数
# =========================================================================

def fitness_raw_ic(
    factor_values: torch.Tensor,
    forward_ret: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """
    裸 IC 适应度：截面 Rank IC 的 ICIR。
    """
    T, N = factor_values.shape
    ics = []
    f_np = factor_values.cpu().numpy()
    r_np = forward_ret.cpu().numpy()
    m_np = mask.cpu().numpy() if mask is not None else np.ones((T, N), dtype=bool)

    from scipy.stats import spearmanr
    for t in range(T):
        valid = m_np[t] & np.isfinite(f_np[t]) & np.isfinite(r_np[t])
        idx = np.where(valid)[0]
        if len(idx) < 30:
            continue
        corr, _ = spearmanr(f_np[t, idx], r_np[t, idx])
        if np.isfinite(corr):
            ics.append(corr)

    if len(ics) < 20:
        return -999.0

    ics = np.array(ics)
    mean = ics.mean()
    std = ics.std(ddof=1)
    if std < 1e-10:
        return -999.0

    return mean / std  # ICIR


def fitness_incremental(
    factor_values: torch.Tensor,
    forward_ret: torch.Tensor,
    mask: torch.Tensor,
    base_factors: torch.Tensor,
    turnover_penalty: float = 0.1,
    parsimony_penalty: float = 0.005,
    node_count: int = 1,
) -> float:
    """
    增量适应度：
    1. 对基准池正交化后取增量 Rank IC
    2. 计算 ICIR
    3. 减去换手惩罚和简洁性惩罚
    """
    from src.evaluation import incremental_ic_series, factor_turnover

    f_np = factor_values.cpu().numpy()
    r_np = forward_ret.cpu().numpy()
    m_np = mask.cpu().numpy() if mask is not None else None
    b_np = base_factors.cpu().numpy()

    # 增量 IC
    inc_ic = incremental_ic_series(f_np, r_np, b_np, m_np)
    valid_ic = inc_ic[np.isfinite(inc_ic)]
    if len(valid_ic) < 20:
        return -999.0

    mean_ic = valid_ic.mean()
    std_ic = valid_ic.std(ddof=1)
    if std_ic < 1e-10:
        return -999.0
    icir = mean_ic / std_ic

    # 换手惩罚
    to = factor_turnover(f_np, m_np)
    valid_to = to[np.isfinite(to)]
    mean_to = valid_to.mean() if len(valid_to) > 0 else 0

    # 总适应度
    fitness = icir - turnover_penalty * mean_to - parsimony_penalty * node_count
    return fitness
