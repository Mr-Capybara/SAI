"""
E10 因子案例（离线）：裸 IC 排序与增量排序各自送审 / 入选的因子长什么样。

取 GP 裸 IC 搜索池（同一批候选，只换排序），对每个 (窗口, 种子)：
  - 两种排序的前 10 个送审因子：表达式、节点数、训练期裸 IC、训练期偏秩增量 IC、
    与各存量因子的训练期秩相关（最大值及对应因子名）、验证期 FM t、是否入选
  - 汇总：送审因子的"增量占比" inc_mean / raw_mean、与存量库的 R²（训练期截面回归）
输出: results/e10_cases/gp.json 与 results/e10_cases/cases.md（论文案例表素材）
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

import numpy as np

from src.engine import analyze_e1 as A
from src.engine.data_loader import load_windows, BASE_NAMES
from src.engine.gp_engine import build_pset, setup_deap
from src.engine.run_e7_selection import load_pool, INPUT_NAMES

OUT_DIR = Path("results/e10_cases")


def base_r2(rs, base_rs):
    """候选（秩标准化）对 7 个存量因子的逐日截面回归 R² 均值。"""
    r2 = []
    for t in range(0, rs.shape[0], 5):
        v = np.isfinite(rs[t]) & np.all(np.isfinite(base_rs[t]), axis=1)
        if v.sum() < 50:
            continue
        X = np.column_stack([np.ones(v.sum()), base_rs[t, v]])
        y = rs[t, v]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        r2.append(1 - res.var() / y.var())
    return float(np.mean(r2)) if r2 else None


def corr_each(rs, base_rs):
    out = []
    for k in range(base_rs.shape[2]):
        b = base_rs[:, :, k]
        v = np.isfinite(rs) & np.isfinite(b)
        out.append(float(np.corrcoef(rs[v], b[v])[0, 1]) if v.sum() > 1000 else np.nan)
    return out


def run_pair(args):
    seed, w = args
    pset = build_pset(INPUT_NAMES); setup_deap(pset)
    raw = load_pool("gp", "raw_ic", seed, w)
    inc = load_pool("gp", "incremental", seed, w)
    if raw is None or inc is None:
        return None
    n = min(len(raw), len(inc)); raw = raw[:n]
    data, _, _ = load_windows(w[0], w[1], w[2], w[3], max_stocks=800, test_end=w[4])
    tr = data["train"]
    base_rs = A.rank_std(tr["base"].numpy(), tr["tradable"].numpy())
    cache = {}
    out = {"seed": seed, "test_year": w[4][:4], "rankers": {}}
    for rk, key in (("raw", "fit_raw"), ("inc", "fit_inc")):
        sent = A.select_distinct(raw, key, data, pset, cache=cache)
        recs = A.admit(sent, data, pset, key)
        adm = {r["expr"]: r for r in recs}
        rows = []
        for c in sent:
            rs = A._signal_rs(c["expr"], tr, pset, cache)
            cs = corr_each(rs, base_rs)
            j = int(np.nanargmax(np.abs(cs)))
            g = adm.get(c["expr"], {})
            rows.append({
                "expr": c["expr"], "nodes": c["nodes"],
                "raw_mean": c["raw_mean"], "inc_mean": c["inc_mean"],
                "raw_icir": c["raw_icir"], "inc_icir": c["inc_icir"], "turnover": c["turnover"],
                "max_corr": cs[j], "max_corr_base": BASE_NAMES[j], "base_corrs": cs,
                "base_r2": base_r2(rs, base_rs),
                "t_fm_val": g.get("t_fm_val"), "admitted": g.get("admitted", False),
            })
        out["rankers"][rk] = rows
    print(f"{w[4][:4]} seed={seed} done", flush=True)
    return out


def fmt(x, nd=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _ok(v):
    return v is not None and np.isfinite(v)


if __name__ == "__main__":
    t0 = time.time()
    if "--summary-only" in sys.argv:
        res = json.load(open(OUT_DIR / "gp.json"))
    else:
        tasks = [(s, w) for w in A.WINDOWS for s in A.SEEDS]
        with ProcessPoolExecutor(max_workers=14) as ex:
            res = [r for r in ex.map(run_pair, tasks) if r is not None]
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(OUT_DIR / "gp.json", "w") as f:
            json.dump(res, f, ensure_ascii=False, default=float)

    lines = ["# E10 因子案例（GP 裸 IC 搜索池，同一批候选只换排序）", ""]
    lines.append("## 汇总（全部窗口 × 种子，前 10 个送审因子）")
    lines.append("")
    lines.append("| 排序 | 训练期裸 IC 均值 | 训练期增量 IC 均值 | 增量/裸 | 存量库 R² | 最大 |ρ| | 验证期 FM t | 入选率 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for rk in ("raw", "inc"):
        rows = [x for r in res for x in r["rankers"][rk]
                if _ok(x["raw_mean"]) and _ok(x["inc_mean"]) and x["raw_mean"] != 0]
        rm = np.array([abs(x["raw_mean"]) for x in rows]); im = np.array([abs(x["inc_mean"]) for x in rows])
        r2 = np.array([x["base_r2"] for x in rows if _ok(x["base_r2"])])
        mc = np.array([abs(x["max_corr"]) for x in rows if _ok(x["max_corr"])])
        tf = np.array([x["t_fm_val"] for x in rows if _ok(x["t_fm_val"])])
        lines.append(f"| {rk} | {rm.mean():.4f} | {im.mean():.4f} | {np.median(im / rm):.2f} | {r2.mean():.3f} | "
                     f"{mc.mean():.3f} | {tf.mean():.2f} | {np.mean([x['admitted'] for x in rows]):.1%} |")
    lines.append("")
    lines.append("## 每个测试年 seed=42 的前 3 个送审因子")
    for r in sorted([r for r in res if r["seed"] == 42], key=lambda r: r["test_year"]):
        lines.append(f"\n### 测试年 {r['test_year']}\n")
        lines.append("| 排序 | 表达式 | 裸 IC | 增量 IC | 存量库 R² | 最相关存量因子 (ρ) | 验证 t | 入选 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for rk in ("raw", "inc"):
            for x in r["rankers"][rk][:3]:
                lines.append(f"| {rk} | `{x['expr']}` | {fmt(x['raw_mean'])} | {fmt(x['inc_mean'])} | "
                             f"{fmt(x['base_r2'], 2)} | {x['max_corr_base']} ({fmt(x['max_corr'], 2)}) | "
                             f"{fmt(x['t_fm_val'], 1)} | {'✓' if x['admitted'] else ''} |")
    (OUT_DIR / "cases.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"done {len(res)} pairs {time.time()-t0:.0f}s", flush=True)
