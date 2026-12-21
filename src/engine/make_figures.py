"""
论文图（静态 PNG，白底，300 dpi）：results/figures/
  fig1_main.png      主结果：四种筛选方案（排序 × 准入）在 GP 与 AlphaGen 上的测试期预测增量
  fig2_by_year.png   逐年：两阶段方法相对单因子筛选基线的增量差
  fig3_gate.png      准入的下行保护：不设准入 vs 增量准入的逐组 D_t 分布
  fig4_library.png   存量库规模：B7 与 B15 下单因子基线与两阶段方法
  fig5_threshold.png 准入门槛敏感性
颜色：参考色板前三槽（蓝 #257de0、橙 #f47230、青 #00b894），经验证适用于全部配对。
单位：$10^{-4}$ RankIC（论文中称"预测增量"）。
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path("results/figures")
SEL = Path("results/e7_selection")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"

font_manager.fontManager.addfont("/usr/share/fonts/SimHei/SimHei.ttf")
plt.rcParams.update({
    "font.family": "SimHei", "axes.unicode_minus": False, "font.size": 10,
    "axes.edgecolor": GRAY, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
})
GEN = {"gp": "GP", "ag": "AlphaGen"}
SCHEMES = [("raw", "raw_t3", "单因子筛选基线"), ("inc", "raw_t3", "仅增量排序"),
           ("raw", "inc_t3", "仅增量准入"), ("inc", "inc_t3", "两阶段方法（本文）")]


def load(gen, lib=""):
    p = SEL / f"{gen}_raw_ic{lib}.json"
    return json.load(open(p)) if p.exists() else None


def year_mean(R, f):
    """先对同一测试年的种子取均值，再对年份等权平均。返回 (年份列表, 逐年值, 总均值)。"""
    years = sorted({r["test_year"] for r in R})
    v = [np.mean([f(r) for r in R if r["test_year"] == y]) for y in years]
    return years, np.array(v), float(np.mean(v))


def D(r, rk, g):
    return r["res"][rk][g]["D"] * 1e4


def fig_main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    colors = [GRAY, "#9fc4ef", "#9fc4ef", BLUE]
    for ax, gen in zip(axes, ("gp", "ag")):
        R = load(gen)
        vals = [year_mean(R, lambda r, a=rk, b=g: D(r, a, b))[2] for rk, g, _ in SCHEMES]
        x = np.arange(len(SCHEMES))
        ax.bar(x, vals, width=0.6, color=colors, edgecolor="white", linewidth=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 1.5, f"{v:.1f}", ha="center", va="bottom", color=TEXT, fontsize=9)
        ax.set_xticks(x, [s[2] for s in SCHEMES], fontsize=8.5)
        ax.set_title(GEN[gen], color=TEXT, fontsize=11)
        ax.axhline(0, color=GRAY, linewidth=0.8)
    axes[0].set_ylabel("测试期预测增量（$10^{-4}$ RankIC）")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_main.png"); plt.close(fig)


def fig_by_year():
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.36
    for i, (gen, c) in enumerate((("gp", BLUE), ("ag", ORANGE))):
        R = load(gen)
        years, v, m = year_mean(R, lambda r: D(r, "inc", "inc_t3") - D(r, "raw", "raw_t3"))
        x = np.arange(len(years)) + (i - 0.5) * w
        ax.bar(x, v, width=w, color=c, edgecolor="white", linewidth=1.5, label=f"{GEN[gen]}（年均 {m:+.1f}）")
    ax.set_xticks(np.arange(len(years)), years)
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set_ylabel("两阶段方法 - 单因子基线\n（$10^{-4}$ RankIC）")
    ax.set_xlabel("测试年")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_by_year.png"); plt.close(fig)


def fig_gate():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, gen in zip(axes, ("gp", "ag")):
        R = load(gen)
        data = [[D(r, "inc", g) for r in R] for g in ("none", "inc_t3")]
        for i, (d, c, nm) in enumerate(zip(data, (GRAY, BLUE), ("不设准入", "增量准入"))):
            jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(d))
            ax.scatter(np.full(len(d), i) + jitter, d, s=28, color=c, edgecolor="white", linewidth=1, zorder=3)
            ax.plot([i - 0.22, i + 0.22], [np.mean(d)] * 2, color=TEXT, linewidth=2, zorder=4)
            ax.text(i + 0.26, np.mean(d), f"均值 {np.mean(d):+.0f}\n最差 {np.min(d):+.0f}",
                    va="center", fontsize=8, color=TEXT2)
        ax.set_xticks([0, 1], ["不设准入", "增量准入"])
        ax.set_xlim(-0.5, 1.9)
        ax.axhline(0, color=GRAY, linewidth=0.8)
        ax.set_title(GEN[gen], color=TEXT, fontsize=11)
    axes[0].set_ylabel("各组测试期预测增量（$10^{-4}$ RankIC）")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_gate.png"); plt.close(fig)


def fig_library():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, gen in zip(axes, ("gp", "ag")):
        rows = []
        for lib, nm in (("", "B7（7 因子）"), ("_large", "B15（15 因子）")):
            R = load(gen, lib)
            if R is None:
                continue
            rows.append((nm, year_mean(R, lambda r: D(r, "raw", "raw_t3"))[2],
                         year_mean(R, lambda r: D(r, "inc", "inc_t3"))[2]))
        x = np.arange(len(rows)); w = 0.34
        ax.bar(x - w / 2, [r[1] for r in rows], width=w, color=GRAY, edgecolor="white", linewidth=1.5, label="单因子筛选基线")
        ax.bar(x + w / 2, [r[2] for r in rows], width=w, color=BLUE, edgecolor="white", linewidth=1.5, label="两阶段方法（本文）")
        for xi, r in zip(x, rows):
            ax.text(xi - w / 2, r[1] + 1.5, f"{r[1]:.1f}", ha="center", fontsize=8.5, color=TEXT)
            ax.text(xi + w / 2, r[2] + 1.5, f"{r[2]:.1f}", ha="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(x, [r[0] for r in rows])
        ax.axhline(0, color=GRAY, linewidth=0.8)
        ax.set_title(GEN[gen], color=TEXT, fontsize=11)
    axes[0].set_ylabel("测试期预测增量（$10^{-4}$ RankIC）")
    axes[1].legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_library.png"); plt.close(fig)


def fig_threshold():
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ts = [2, 3, 4]
    rows = []
    for gen, c in (("gp", BLUE), ("ag", ORANGE)):
        R = load(gen)
        v = [year_mean(R, lambda r, t=t: D(r, "inc", f"inc_t{t}"))[2] for t in ts]
        n = [np.mean([r["res"]["inc"][f"inc_t{t}"]["n_sel"] for r in R]) for t in ts]
        ax.plot(ts, v, color=c, linewidth=2, marker="o", markersize=7, markeredgecolor="white", label=GEN[gen])
        rows.append((GEN[gen], n))
    ax.set_xticks(ts, [f"t > {t}" + ("（本文）" if t == 3 else "") + "\n" +
                       " / ".join(f"{nm} {n[i]:.1f}" for nm, n in rows) for i, t in enumerate(ts)])
    ax.set_xlabel("验证期准入门槛（第二行为平均入选因子数）")
    ax.set_xlim(1.7, 4.3)
    ax.set_ylabel("测试期预测增量（$10^{-4}$ RankIC）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_threshold.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_main(); fig_by_year(); fig_gate(); fig_library(); fig_threshold()
    print("written", sorted(p.name for p in OUT.glob("*.png")))
