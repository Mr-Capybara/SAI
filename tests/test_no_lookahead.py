"""
算子防未来函数测试：
改动 t+1 时刻之后的数据，t 时刻的输出必须完全不变。
"""

import torch
import numpy as np
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

from src.engine.operators import (
    op_add, op_sub, op_mul, op_div, op_abs, op_log, op_sign, op_neg,
    ts_mean, ts_std, ts_delta, ts_delay, ts_rank, ts_max, ts_min, ts_corr,
    cs_rank, cs_zscore, cs_scale,
)


def test_no_lookahead(op_func, args_factory, window=None, name=""):
    """
    通用防未来函数测试。

    args_factory(seed) 返回算子需要的输入 tuple。
    修改 t 之后的数据后，t 时刻输出不应变化。
    """
    T, N = 100, 50
    t_check = 60  # 检查第 60 天

    torch.manual_seed(42)
    args_orig = args_factory(T, N)

    if window is not None:
        out_orig = op_func(*args_orig, window)
    else:
        out_orig = op_func(*args_orig)

    val_orig = out_orig[t_check].clone()

    # 修改 t_check+1 之后的数据
    args_modified = tuple(a.clone() for a in args_orig)
    for a in args_modified:
        a[t_check + 1:] = torch.randn_like(a[t_check + 1:]) * 100

    if window is not None:
        out_mod = op_func(*args_modified, window)
    else:
        out_mod = op_func(*args_modified)

    val_mod = out_mod[t_check]

    # 比较（允许 NaN 对 NaN）
    nan_orig = torch.isnan(val_orig)
    nan_mod = torch.isnan(val_mod)

    if not torch.equal(nan_orig, nan_mod):
        print(f"FAIL {name}: NaN 位置不同")
        return False

    finite = ~nan_orig
    if finite.any():
        diff = (val_orig[finite] - val_mod[finite]).abs().max().item()
        if diff > 1e-6:
            print(f"FAIL {name}: 最大差异 = {diff:.2e}")
            return False

    print(f"PASS {name}")
    return True


def make_1_input(T, N):
    return (torch.randn(T, N),)


def make_2_inputs(T, N):
    return (torch.randn(T, N), torch.randn(T, N))


def main():
    all_pass = True

    # 数学算子
    for name, op in [("add", op_add), ("sub", op_sub),
                      ("mul", op_mul), ("div", op_div)]:
        all_pass &= test_no_lookahead(op, make_2_inputs, name=name)

    for name, op in [("abs", op_abs), ("log", op_log),
                      ("sign", op_sign), ("neg", op_neg)]:
        all_pass &= test_no_lookahead(op, make_1_input, name=name)

    # 时序算子
    for w in [5, 10, 20]:
        for name, op in [("ts_mean", ts_mean), ("ts_std", ts_std),
                          ("ts_delta", ts_delta), ("ts_delay", ts_delay),
                          ("ts_rank", ts_rank), ("ts_max", ts_max),
                          ("ts_min", ts_min)]:
            all_pass &= test_no_lookahead(op, make_1_input, window=w,
                                           name=f"{name}_w{w}")

        all_pass &= test_no_lookahead(ts_corr, make_2_inputs, window=w,
                                       name=f"ts_corr_w{w}")

    # 截面算子
    for name, op in [("cs_rank", cs_rank), ("cs_zscore", cs_zscore),
                      ("cs_scale", cs_scale)]:
        all_pass &= test_no_lookahead(op, make_1_input, name=name)

    print(f"\n{'全部通过' if all_pass else '存在失败'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
