"""
E3 消融（离线）：评价分数的各组成部分是否必要。

同一候选池（两次搜索日志合并，预算对齐后的全部有效候选），按不同评分取
前 10 个不同信号 → 同一验证准入 → 测试期 D_t 与因子级增量 IC。

变体：
  full          |inc_icir| - 0.1*换手 - 0.005*节点数
  no_turnover   |inc_icir| - 0.005*节点数
  no_parsimony  |inc_icir| - 0.1*换手
  no_penalty    |inc_icir|
  raw           |raw_icir| - 0.1*换手 - 0.005*节点数   (即裸 IC 评分)
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json, warnings, time
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from deap import gp as deap_gp

from src.engine import analyze_e1 as A
from src.engine.run_e1 import TURNOVER_PENALTY, PARSIMONY_PENALTY
from src.engine.data_loader import load_windows, eval_on
from src.engine.gp_engine import build_pset, setup_deap
from src.evaluation.fast_eval import fast_incremental_ic_series

INPUT_NAMES = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]

VARIANTS = ["full", "no_turnover", "no_parsimony", "no_penalty", "raw"]


def score_variant(c, vname):
    """由日志字段重算变体分数。"""
    icir = c.get("inc_icir")
    if icir is None:
        return -999.0
    if vname == "raw":
        return c["fit_raw"]
    s = abs(icir)
    if vname == "full":
        return s - TURNOVER_PENALTY * (c.get("turnover") or 0) - PARSIMONY_PENALTY * c["nodes"]
    if vname == "no_turnover":
        return s - PARSIMONY_PENALTY * c["nodes"]
    if vname == "no_parsimony":
        return s - TURNOVER_PENALTY * (c.get("turnover") or 0)
    if vname == "no_penalty":
        return s
    raise ValueError(vname)


def run_pair(idx):
    R = json.load(open("results/e1_v2/four_grid.json"))
    r = R[idx]
    w = [w for w in A.WINDOWS if w[4][:4] == r["test_year"]][0]
    seed = r["seed"]
    raw = A.load_search("raw_ic", seed, w)
    inc = A.load_search("incremental", seed, w)
    if raw is None or inc is None:
        return None
    n = min(len(raw), len(inc))
    pool = []
    seen = set()
    for c in raw[:n] + inc[:n]:
        if c["expr"] in seen:
            continue
        seen.add(c["expr"])
        pool.append(c)

    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    te = data["test"]
    fwd_te, mask_te, base_te = te["fwd"].numpy(), te["mask"].numpy(), te["base"].numpy()
    pset = build_pset(INPUT_NAMES)
    setup_deap(pset)
    sig_cache = {}

    out = {"seed": seed, "test_year": r["test_year"], "n_pool": len(pool), "variants": {}}
    for vname in VARIANTS:
        key = "fit_raw" if vname == "raw" else "fit_inc"
        cands = [dict(c, **{key: score_variant(c, vname)}) for c in pool]
        sent = A.select_distinct(cands, key, data, pset, cache=sig_cache)
        recs = A.admit(sent, data, pset, key)
        sel = A.dedupe_admitted(recs, data)
        if sel:
            b, bs = A.downstream(data, sel)
            d = bs - b
            D = float(np.nanmean(d))
        else:
            D = 0.0
        out["variants"][vname] = {"n_sent": len(recs), "n_sel": len(sel), "D": D,
                                  "exprs": [s["expr"] for s in sel]}
    return out


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = [x for x in ex.map(run_pair, range(21)) if x is not None]
    with open("results/e1_v2/e3_offline.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=float)
    print(f"done {len(res)} pairs, {time.time()-t0:.0f}s", flush=True)
