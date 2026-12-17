"""
E3 消融实验：逐一去除增量适应度的各组成部分，验证每项设计的必要性。

消融方案：
  full        完整增量适应度（对照）
  no_turnover 去掉换手惩罚
  no_parsimony 去掉简洁性惩罚
  no_ortho    去掉正交化（退化为裸 ICIR + 惩罚）
  depth3      深度限制改为 3
  depth5      深度限制改为 5
"""
import sys
sys.path.insert(0, "/home/yinzehua/project/SAI")

import hashlib, json, random, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from src.engine.operators import set_device, ts_delta, ts_delay, ts_mean, ts_std
from src.engine.gp_engine import (
    build_pset, setup_deap, compile_expr, evaluate_expr,
    expr_to_string, expr_node_count,
)
from src.evaluation.fast_eval import (
    compute_fitness_raw, compute_fitness_incremental,
    fast_rank_ic_series, fast_incremental_ic_series, fast_turnover,
)
from src.evaluation import newey_west_t
from deap import tools, algorithms

warnings.filterwarnings("ignore")
set_device("cpu")

TRAIN_START, TRAIN_END = "20170101", "20191231"
VAL_START, VAL_END = "20200101", "20201231"
SEEDS = [42, 123, 456]
MAX_STOCKS = 800
POP_SIZE = 200
N_GEN = 20

ABLATIONS = {
    "full":          {"turnover_pen": 0.1, "parsimony": 0.005, "ortho": True, "depth": 4},
    "no_turnover":   {"turnover_pen": 0.0, "parsimony": 0.005, "ortho": True, "depth": 4},
    "no_parsimony":  {"turnover_pen": 0.1, "parsimony": 0.0,   "ortho": True, "depth": 4},
    "no_ortho":      {"turnover_pen": 0.1, "parsimony": 0.005, "ortho": False,"depth": 4},
    "depth3":        {"turnover_pen": 0.1, "parsimony": 0.005, "ortho": True, "depth": 3},
    "depth5":        {"turnover_pen": 0.1, "parsimony": 0.005, "ortho": True, "depth": 5},
}


def load_data():
    panel = pd.read_parquet("data_store/processed/panel.parquet")
    train_df = panel[(panel["trade_date"] >= TRAIN_START) & (panel["trade_date"] <= TRAIN_END)]
    stock_counts = train_df.groupby("ts_code")["trade_date"].count()
    top_stocks = stock_counts.nlargest(MAX_STOCKS).index.tolist()
    stocks = sorted(top_stocks)

    result = {}
    for period, start, end in [("train", TRAIN_START, TRAIN_END), ("val", VAL_START, VAL_END)]:
        df = panel[(panel["trade_date"] >= start) & (panel["trade_date"] <= end) & (panel["ts_code"].isin(stocks))]
        dates = sorted(df["trade_date"].unique())
        def to_t(col):
            return torch.tensor(df.pivot(index="trade_date", columns="ts_code", values=col).reindex(index=dates, columns=stocks).values.astype(np.float32))

        inputs = {n: to_t(n) for n in ["open_adj","high_adj","low_adj","close_adj","vol","amount","turnover_rate_f","total_mv"]}
        fwd = to_t("fwd_ret_5d")
        mask = to_t("tradable").bool() & torch.isfinite(fwd)
        close = inputs["close_adj"]
        base = torch.stack([
            inputs["total_mv"].log(),
            ts_delta(close,5)/(ts_delay(close,5)+1e-10),
            ts_delta(close,10)/(ts_delay(close,10)+1e-10),
            ts_delta(close,20)/(ts_delay(close,20)+1e-10),
            inputs["turnover_rate_f"],
            ts_mean(inputs["turnover_rate_f"],20),
            ts_std(ts_delta(close,1)/(ts_delay(close,1)+1e-10),20),
        ], dim=2)
        result[period] = {"inputs": inputs, "fwd": fwd, "mask": mask, "base": base, "dates": dates}

    return result, stocks


def run_ablation(name, cfg, seed, data):
    random.seed(seed); np.random.seed(seed)
    input_names = list(data["train"]["inputs"].keys())
    pset = build_pset(input_names)
    toolbox = setup_deap(pset, max_depth=cfg["depth"])

    fwd_np = data["train"]["fwd"].numpy()
    mask_np = data["train"]["mask"].numpy()
    base_np = data["train"]["base"].numpy()
    seen = set()

    def eval_ind(individual):
        expr_str = expr_to_string(individual)
        h = hashlib.md5(expr_str.encode()).hexdigest()[:16]
        if h in seen: return (-999.0,)
        seen.add(h)
        func = compile_expr(individual, pset)
        fv = evaluate_expr(func, data["train"]["inputs"])
        if fv is None: return (-999.0,)
        fv_np = fv.numpy()
        nodes = expr_node_count(individual)
        if cfg["ortho"]:
            fit = compute_fitness_incremental(fv_np, fwd_np, base_np, mask_np, nodes,
                                              turnover_penalty=cfg["turnover_pen"],
                                              parsimony=cfg["parsimony"])
        else:
            fit = compute_fitness_raw(fv_np, fwd_np, mask_np, nodes, parsimony=cfg["parsimony"])
            to = fast_turnover(fv_np, mask_np)
            vt = to[np.isfinite(to)]
            if len(vt) > 0: fit -= cfg["turnover_pen"] * vt.mean()
        return (fit,)

    toolbox.register("evaluate", eval_ind)
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(5)
    t0 = time.time()
    pop, _ = algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=N_GEN, halloffame=hof, verbose=False)
    elapsed = time.time() - t0

    # 评估 Top5
    fwd_val_np = data["val"]["fwd"].numpy()
    mask_val_np = data["val"]["mask"].numpy()
    base_val_np = data["val"]["base"].numpy()
    results = []
    for i, ind in enumerate(hof[:5]):
        func = compile_expr(ind, pset)
        fv_val = evaluate_expr(func, data["val"]["inputs"])
        fv_tr = evaluate_expr(func, data["train"]["inputs"])
        if fv_val is None or fv_tr is None: continue
        ic_val = fast_incremental_ic_series(fv_val.numpy(), fwd_val_np, base_val_np, mask_val_np)
        v = ic_val[np.isfinite(ic_val)]
        to_val = fast_turnover(fv_val.numpy(), mask_val_np)
        vt = to_val[np.isfinite(to_val)]
        results.append({
            "rank": i+1, "nodes": expr_node_count(ind),
            "val_inc_ic": float(v.mean()) if len(v)>0 else None,
            "val_inc_t": float(newey_west_t(pd.Series(v))) if len(v)>10 else None,
            "val_turnover": float(vt.mean()) if len(vt)>0 else None,
        })
    return {"name": name, "seed": seed, "elapsed": elapsed, "n_evals": len(seen), "top": results}


def main():
    print("=== E3 消融实验 ===")
    data, stocks = load_data()
    print(f"  股票: {len(stocks)}, 训练: {TRAIN_START}~{TRAIN_END}")

    out_dir = Path("results/e3"); out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    for abl_name, cfg in ABLATIONS.items():
        for seed in SEEDS:
            tag = f"{abl_name}_seed{seed}"
            out_path = out_dir / f"{tag}.json"
            if out_path.exists():
                print(f"  跳过: {tag}")
                with open(out_path) as f: all_results.append(json.load(f))
                continue
            print(f"\n  运行: {tag} (depth={cfg['depth']}, ortho={cfg['ortho']}, to_pen={cfg['turnover_pen']}, pars={cfg['parsimony']})")
            r = run_ablation(abl_name, cfg, seed, data)
            with open(out_path, "w") as f: json.dump(r, f, indent=2)
            all_results.append(r)
            if r["top"]:
                t1 = r["top"][0]
                print(f"    Top1: inc_IC={t1['val_inc_ic']:+.4f} t={t1['val_inc_t']:+.2f} to={t1['val_turnover']:.3f} nodes={t1['nodes']}")

    # 汇总
    print("\n" + "=" * 70)
    print("E3 汇总")
    print(f"{'方案':14s} {'inc_IC':>10s} {'inc_t':>8s} {'turnover':>10s} {'nodes':>7s}")
    for abl_name in ABLATIONS:
        subs = [r for r in all_results if r["name"] == abl_name]
        ics, ts, tos, nds = [], [], [], []
        for r in subs:
            if r["top"]:
                t1 = r["top"][0]
                if t1["val_inc_ic"] is not None: ics.append(t1["val_inc_ic"])
                if t1["val_inc_t"] is not None: ts.append(t1["val_inc_t"])
                if t1["val_turnover"] is not None: tos.append(t1["val_turnover"])
                nds.append(t1["nodes"])
        if ics:
            print(f"{abl_name:14s} {np.mean(ics):+10.4f} {np.mean(ts):+8.2f} {np.mean(tos):10.3f} {np.mean(nds):7.1f}")

if __name__ == "__main__":
    main()
