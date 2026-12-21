"""
汇总全部实验的主要数字，写成论文可直接引用的 Markdown 表：results/summary/main_results.md

只读取各实验已保存的 JSON，不重新计算。检验：配对 t（均值 / 标准误）与 Wilcoxon 符号秩检验
（剔除差值为 0 的配对，即两组均无入选的组）。
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

OUT = Path("results/summary")
CELLS = ["1_raw_raw", "2_raw_inc", "3_inc_raw", "4_inc_inc"]
CELL_NAME = {"1_raw_raw": "① 裸/裸", "2_raw_inc": "② 裸/增量", "3_inc_raw": "③ 增量/裸", "4_inc_inc": "④ 增量/增量"}
GEN_NAME = {"gp": "GP", "ag": "AlphaGen"}


def load(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def stat(a, scale=1e4):
    a = np.array([x for x in a if x is not None and np.isfinite(x)], float)
    if len(a) == 0:
        return {"mean": np.nan, "t": np.nan, "p": np.nan, "wins": "", "n": 0}
    t = a.mean() / (a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 and a.std() > 0 else np.nan
    nz = a[a != 0]
    p = wilcoxon(nz).pvalue if len(nz) > 5 else np.nan
    return {"mean": a.mean() * scale, "t": t, "p": p, "wins": f"{int((nz > 0).sum())}/{len(nz)}", "n": len(a)}


def f(s, unit="bp", nd=1):
    if not np.isfinite(s["mean"]):
        return "—"
    t = f"{s['t']:.2f}" if np.isfinite(s["t"]) else "—"
    p = f"{s['p']:.3f}" if np.isfinite(s["p"]) else "—"
    return f"{s['mean']:+.{nd}f}{unit} (t={t}, p={p})"


def four_grid_table(gen, path):
    R = load(path)
    if not R:
        return []
    L = [f"\n### {GEN_NAME[gen]}：四格测试期 D_t（{len(R)} 组 = 7 窗口 × 3 种子）\n",
         "| 格（搜索反馈/事后重排） | D_t 均值 | 平均入选数 | 中位数 |", "|---|---|---|---|"]
    for c in CELLS:
        d = [r["cells"][c]["D_mean"] for r in R]
        L.append(f"| {CELL_NAME[c]} | {f(stat(d))} | {np.mean([r['cells'][c]['n_admitted'] for r in R]):.2f} | "
                 f"{np.median(d) * 1e4:+.1f}bp |")
    L += ["", "| 对比 | 差值 | 胜/有效组 |", "|---|---|---|"]
    for a, b, lab in [("2_raw_inc", "1_raw_raw", "增量重排效应（裸搜索下）②−①"),
                      ("4_inc_inc", "3_inc_raw", "增量重排效应（增量搜索下）④−③"),
                      ("3_inc_raw", "1_raw_raw", "增量搜索效应（裸重排下）③−①"),
                      ("4_inc_inc", "2_raw_inc", "增量搜索效应（增量重排下）④−②"),
                      ("4_inc_inc", "1_raw_raw", "整体 ④−①")]:
        s = stat([r["cells"][a]["D_mean"] - r["cells"][b]["D_mean"] for r in R])
        L.append(f"| {lab} | {f(s)} | {s['wins']} |")
    return L


def econ_table(gen, path):
    R = load(path)
    if not R:
        return []
    L = [f"\n### {GEN_NAME[gen]}：经济终点（多头前 10%、5 日调仓、扣费，B+S 相对 B 的年化超额差）\n",
         "| 格 | 有入选的组 | 全部组（无入选计 0） |", "|---|---|---|"]
    for c in CELLS:
        d, d0 = [], []
        for r in R:
            x = r["cells"][c]
            if x is None:
                d0.append(0.0); continue
            v = x["cell"]["ann_excess"] - x["B_same"]["ann_excess"]
            if np.isfinite(v):
                d.append(v); d0.append(v)
        L.append(f"| {CELL_NAME[c]} | {f(stat(d, 100), 'pp', 2)} [n={len(d)}] | {f(stat(d0, 100), 'pp', 2)} |")
    return L


def e7_table(gen):
    L = []
    for pool in ("raw_ic", "incremental"):
        R = load(f"results/e7_selection/{gen}_{pool}.json")
        if not R:
            continue
        L += [f"\n### {GEN_NAME[gen]}（{'裸 IC' if pool == 'raw_ic' else '增量'}搜索池）：选择规则对比\n",
              "| 送审排序 \\ 准入 | 不设准入 | 裸 IC t>3 | 增量 t>2 | 增量 t>3（主设置） | 增量 t>4 | 送审与存量最大 |ρ| |",
              "|---|---|---|---|---|---|---|"]
        for rk, nm in [("raw", "裸 IC"), ("corr07", "裸 IC + 相关过滤 0.7"),
                       ("corr05", "裸 IC + 相关过滤 0.5"), ("inc", "增量（本方法）")]:
            cells = []
            for g in ["none", "raw_t3", "inc_t2", "inc_t3", "inc_t4"]:
                cells.append(f"{np.mean([r['res'][rk][g]['D'] for r in R]) * 1e4:+.1f} "
                             f"({np.mean([r['res'][rk][g]['n_sel'] for r in R]):.1f})")
            mc = np.mean([r["res"][rk]["sent_max_base_corr"] for r in R if r["res"][rk]["sent_max_base_corr"] is not None])
            L.append(f"| {nm} | " + " | ".join(cells) + f" | {mc:.3f} |")
        L += ["", "单元格：D_t 均值 bp（平均入选数）。", "", "| 关键对比（配对） | 差值 | 胜/有效组 |", "|---|---|---|"]
        for lab, (a, b) in {"本方法 vs 传统（增量排序+增量准入 vs 裸排序+裸准入）": (("inc", "inc_t3"), ("raw", "raw_t3")),
                            "排序：增量 vs 裸（同一增量准入）": (("inc", "inc_t3"), ("raw", "inc_t3")),
                            "排序：增量 vs 相关过滤 0.7（同一增量准入）": (("inc", "inc_t3"), ("corr07", "inc_t3")),
                            "准入：增量 vs 裸（同一增量排序）": (("inc", "inc_t3"), ("inc", "raw_t3")),
                            "准入 vs 不设准入（同一增量排序）": (("inc", "inc_t3"), ("inc", "none"))}.items():
            s = stat([r["res"][a[0]][a[1]]["D"] - r["res"][b[0]][b[1]]["D"] for r in R])
            L.append(f"| {lab} | {f(s)} | {s['wins']} |")
        L += ["", "| 下行风险（增量排序） | 均值 | 标准差 | 最差组 | 负值组数 | 2024–25 均值 | 均值/标准差 |", "|---|---|---|---|---|---|---|"]
        for g, nm in [("none", "不设准入"), ("raw_t3", "裸 IC 准入"), ("inc_t3", "增量准入")]:
            d = np.array([r["res"]["inc"][g]["D"] for r in R]) * 1e4
            late = np.array([r["res"]["inc"][g]["D"] for r in R if r["test_year"] in ("2024", "2025")]) * 1e4
            L.append(f"| {nm} | {d.mean():+.1f} | {d.std():.1f} | {d.min():+.1f} | {int((d < -10).sum())}/{len(d)} | "
                     f"{late.mean():+.1f} | {d.mean() / d.std():.2f} |")
    return L


def e8_table(gen):
    R = load(f"results/e8_library/{gen}.json")
    if not R:
        return []
    L = [f"\n### {GEN_NAME[gen]}：存量因子库规模（裸 IC 搜索池，同一批候选）\n",
         "| 存量库 | 裸 IC 排序 D_t（入选数） | 增量排序 D_t（入选数） | 增量 − 裸 | 胜/有效组 | 基准 IC_B |",
         "|---|---|---|---|---|---|"]
    for lib in ("small", "base", "large"):
        raw = [r["libs"][lib]["raw"]["D"] for r in R]; inc = [r["libs"][lib]["inc"]["D"] for r in R]
        s = stat(np.array(inc) - np.array(raw))
        L.append(f"| K={R[0]['libs'][lib]['K']} | {np.mean(raw) * 1e4:+.1f} ({np.mean([r['libs'][lib]['raw']['n_sel'] for r in R]):.2f}) | "
                 f"{np.mean(inc) * 1e4:+.1f} ({np.mean([r['libs'][lib]['inc']['n_sel'] for r in R]):.2f}) | "
                 f"{f(s)} | {s['wins']} | {np.mean([r['libs'][lib]['ic_B'] for r in R]):.4f} |")
    return L


def e9_table(gen):
    R = load(f"results/e9_pool/{gen}.json")
    if not R:
        return []
    L = [f"\n### {GEN_NAME[gen]}：两种搜索反馈得到的候选池质量（训练期增量分数前 100 个不同信号的测试期偏秩 IC）\n",
         "| 指标 | 裸 IC 搜索池 | 增量搜索池 | 差值 |", "|---|---|---|---|"]
    for k, nm in [("mean_top10", "前 10 测试期增量 IC 均值"), ("mean_top100", "前 100 测试期增量 IC 均值"),
                  ("max", "测试期增量 IC 最大值"), ("frac_gt_001", "测试期增量 IC > 0.01 的比例"),
                  ("rank_corr_train_test", "训练分数与测试增量 IC 的秩相关")]:
        a = np.array([r["pools"]["raw_ic"][k] for r in R], float); b = np.array([r["pools"]["incremental"][k] for r in R], float)
        v = np.isfinite(a) & np.isfinite(b)
        s = stat(b[v] - a[v], 1)
        L.append(f"| {nm} | {a[v].mean():.4f} | {b[v].mean():.4f} | {s['mean']:+.4f} (t={s['t']:.2f}, p={s['p']:.3f}) |")
    return L


def e11_table(gen):
    R = load(f"results/e11_lgbm/{gen}.json")
    if not R:
        return []
    L = [f"\n### {GEN_NAME[gen]}：下游模型换为 LightGBM（同一批入选因子）\n",
         "| 格 / 对比 | LightGBM D_t | 岭回归 D_t |", "|---|---|---|"]
    for c in CELLS:
        L.append(f"| {CELL_NAME[c]} | {f(stat([r['cells'][c]['D_lgb'] for r in R]))} | {f(stat([r['cells'][c]['D_ridge'] for r in R]))} |")
    for a, b in [("2_raw_inc", "1_raw_raw"), ("4_inc_inc", "3_inc_raw")]:
        L.append(f"| {CELL_NAME[a]} − {CELL_NAME[b]} | {f(stat([r['cells'][a]['D_lgb'] - r['cells'][b]['D_lgb'] for r in R]))} | "
                 f"{f(stat([r['cells'][a]['D_ridge'] - r['cells'][b]['D_ridge'] for r in R]))} |")
    return L


def reliability():
    L = ["\n## 统计可靠性控制\n"]
    s = load("results/e2a_v2/summary.json")
    if s:
        import glob
        n_sent = sum(json.load(open(p))["n_sent"] for p in glob.glob("results/e2a_v2/placebo_perm*.json"))
        L.append(f"- E2a 假因子（股票列固定置换，GP 增量搜索 + 同一准入）：{s['n_perms']} 次置换共送审 {n_sent} 个候选，"
                 f"通过准入 {s['total_pass']} 个（{s['total_pass'] / max(n_sent, 1):.1%}），"
                 f"有假发现的置换 {s['any_admit_perms']}/{s['n_perms']}。")
    b = load("results/e2b_synth.json")
    if b:
        sm = b["summary"]
        red = [k for k in sm if not k.startswith("signal_")]
        L.append("- E2b 半合成（已知真值）：冗余类型 " + "、".join(f"{k} {sm[k]['admitted']}/{sm[k]['n']}" for k in red) +
                 "；真实增量信号 " + "、".join(f"强度 {k.split('_')[1]} {sm[k]['admitted']}/{sm[k]['n']}" for k in sm if k.startswith("signal_")) + "。")
    return L


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# 主要实验结果汇总", "",
         "D_t = 测试期逐日 RankIC(h_{B+S}) − RankIC(h_B)，单位 bp（0.01% 秩相关）；"
         "B 为 7 个存量因子，S 为入选的新因子；无入选时 D_t = 0。", "",
         "## 四格实验（E1 / E6）"]
    L += four_grid_table("gp", "results/e1_v2/four_grid.json")
    L += four_grid_table("ag", "results/e6_alphagen/four_grid.json")
    L += ["\n## 经济终点（E4）"]
    L += econ_table("gp", "results/e1_v2/e4_economic.json")
    L += econ_table("ag", "results/e6_alphagen/e4_economic.json")
    L += ["\n## 选择规则对比与准入敏感性（E7）"]
    L += e7_table("gp") + e7_table("ag")
    L += ["\n## 存量因子库规模（E8）"]
    L += e8_table("gp") + e8_table("ag")
    L += ["\n## 搜索反馈对候选池的影响（E9）"]
    L += e9_table("gp") + e9_table("ag")
    L += ["\n## 下游模型稳健性（E11）"]
    L += e11_table("gp") + e11_table("ag")
    L += reliability()
    (OUT / "main_results.md").write_text("\n".join(L), encoding="utf-8")
    print(f"written {OUT / 'main_results.md'} ({len(L)} lines)")
