"""
E8 存量因子库规模（离线，复用裸 IC 搜索的候选池）。

同一批候选（搜索时不依赖存量库，故对所有库公平），只更换存量库 L：
  small (3)  : log_mv, rev20, turnover_20d
  base  (7)  : 主实验的 7 个
  large (15) : 7 个 + 动量60/120(跳过20日)、波动60、Amihud20、量价相关20、振幅20、高低位20、成交额比20
对每个 L：训练期按 L 重算候选的偏秩增量分数 → 两种送审排序（裸 / 增量）→ 验证期准入（控制 L）
→ 测试期 D_t = RankIC(h_{L+S}) − RankIC(h_L)。
预期：库越大，裸 IC 排序选中的候选越可能已被库覆盖，增量排序的优势越大。

计算量近似：按新库重算偏秩分数只对"裸分数前 pre 个 ∪ 原 7 因子增量分数前 pre 个"的候选进行
（默认 pre=300，约占池的 1/4~1/3）。送审只取前 10，落在这个并集之外的候选进入前 10 的可能性很小。

用法: python src/engine/run_e8_library.py --gen gp|ag
输出: results/e8_library/{gen}.json
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

import numpy as np
import torch

from src.engine import analyze_e1 as A
from src.engine.data_loader import load_windows, eval_expr
from src.engine.gp_engine import build_pset, setup_deap
from src.engine.operators import ts_mean, ts_std, ts_delta, ts_delay, ts_max, ts_min, ts_corr
from src.engine.run_e1 import icir, fitness_from
from src.engine.run_e7_selection import load_pool, INPUT_NAMES
from src.evaluation.fast_eval import fast_incremental_ic_series

OUT_DIR = Path("results/e8_library")
LIBS = ["small", "base", "large"]
SMALL_IDX = [0, 3, 5]   # log_mv, rev20, turnover_20d（在 7 个基准中的位置）


def extra_factors(inp):
    """在 inputs_full 上计算 8 个附加存量因子，(T_full, N, 8)。"""
    close, high, low = inp["close_adj"], inp["high_adj"], inp["low_adj"]
    vol, amount = inp["vol"], inp["amount"]
    ret1 = ts_delta(close, 1) / (ts_delay(close, 1) + 1e-10)
    past = ts_delay(close, 20)
    fs = [
        (past - ts_delay(close, 60)) / (ts_delay(close, 60) + 1e-10),
        (past - ts_delay(close, 120)) / (ts_delay(close, 120) + 1e-10),
        ts_std(ret1, 60),
        ts_mean(ret1.abs() / (amount + 1e-10), 20),
        ts_corr(close, vol, 20),
        ts_mean((high - low) / (close + 1e-10), 20),
        (close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 1e-10),
        amount / (ts_mean(amount, 20) + 1e-10),
    ]
    return torch.stack(fs, dim=2)


def set_library(data, lib, base7):
    for p, d in data.items():
        b = base7[p]
        if lib == "small":
            d["base"] = b[:, :, SMALL_IDX]
        elif lib == "base":
            d["base"] = b
        else:
            ex = extra_factors(d["inputs_full"])[d["keep"]]
            d["base"] = torch.cat([b, ex], dim=2)


def rescore(cands, data, pset):
    """按当前存量库重算训练期偏秩增量 ICIR 与 fit_inc（裸分数与库无关，保持不变）。"""
    tr = data["train"]
    fwd, mask, base = tr["fwd"].numpy(), tr["mask"].numpy(), tr["base"].numpy()
    cache, out = {}, []
    for c in cands:
        fv = eval_expr(c["expr"], tr, pset)
        if fv is None:
            continue
        im, ii, inn = icir(fast_incremental_ic_series(fv, fwd, base, mask, cache=cache))
        sc = {"inc_icir": ii, "raw_icir": c["raw_icir"], "turnover": c["turnover"]}
        out.append(dict(c, inc_mean=im, inc_icir=ii, fit_inc=fitness_from(sc, c["nodes"], "incremental")))
    return out


def run_pair(args):
    gen, seed, w, pre = args
    pset = build_pset(INPUT_NAMES); setup_deap(pset)
    raw = load_pool(gen, "raw_ic", seed, w)
    inc = load_pool(gen, "incremental", seed, w)
    if raw is None or inc is None:
        return None
    n = min(len(raw), len(inc))
    raw = raw[:n]
    # 只需重算可能进入送审的候选：按裸分数与原增量分数各取前 pre 个的并集
    if pre:
        keep = {c["expr"] for c in sorted(raw, key=lambda x: x["fit_raw"], reverse=True)[:pre]}
        keep |= {c["expr"] for c in sorted(raw, key=lambda x: x["fit_inc"], reverse=True)[:pre]}
        cand_inc = [c for c in raw if c["expr"] in keep]
    else:
        cand_inc = raw
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    base7 = {p: d["base"] for p, d in data.items()}
    out = {"gen": gen, "seed": seed, "test_year": w[4][:4], "n_budget": n, "libs": {}}
    for lib in LIBS:
        set_library(data, lib, base7)
        scored = raw if lib == "base" else rescore(cand_inc, data, pset)
        if lib == "base" and pre:
            scored = cand_inc
        cache = {}
        res = {"K": int(data["train"]["base"].shape[2])}
        b_mean = None
        for rk, key in (("raw", "fit_raw"), ("inc", "fit_inc")):
            pool = raw if rk == "raw" else scored
            sent = A.select_distinct(pool, key, data, pset, cache=cache)
            recs = A.admit(sent, data, pset, key)
            sel = A.dedupe_admitted(recs, data)
            b, bs = A.downstream(data, sel)
            b_mean = float(np.nanmean(b)) if b_mean is None else b_mean
            res[rk] = {"n_sent": len(recs), "n_sel": len(sel), "D": float(np.nanmean(bs - b)),
                       "exprs": [s["expr"] for s in sel]}
        res["ic_B"] = b_mean
        out["libs"][lib] = res
    print(f"[{gen}] {w[4][:4]} seed={seed} " + " ".join(
        f"{lib}(K={out['libs'][lib]['K']}): raw {out['libs'][lib]['raw']['D']*1e4:+.0f}/{out['libs'][lib]['raw']['n_sel']} "
        f"inc {out['libs'][lib]['inc']['D']*1e4:+.0f}/{out['libs'][lib]['inc']['n_sel']}" for lib in LIBS), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", choices=["gp", "ag"], required=True)
    ap.add_argument("--workers", type=int, default=21)
    ap.add_argument("--pre", type=int, default=300,
                    help="重算增量分数的候选数（按裸分数与原增量分数各取前 pre 个）；0 为全部")
    a = ap.parse_args()
    tasks = [(a.gen, s, w, a.pre) for w in A.WINDOWS for s in A.SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = [r for r in ex.map(run_pair, tasks) if r is not None]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{a.gen}.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs {time.time()-t0:.0f}s", flush=True)
