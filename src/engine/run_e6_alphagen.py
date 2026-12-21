"""
E6：原版 AlphaGen 生成器上的增量评价迁移实验。

生成器、动作空间、策略网络与 PPO 超参数均为 AlphaGen 原设置（scripts/rl.py），
只替换奖励：
  raw_ic      : 单因子 |ICIR| − 惩罚（与 GP 的 raw_ic 搜索反馈相同）
  incremental : 偏秩增量 |ICIR| − 惩罚（与 GP 的 incremental 搜索反馈相同）
  native      : AlphaGen 原生线性因子池奖励（额外参照组）
训练只读训练期标签；有效去重候选数达到预算即停（与 GP 相同的预算口径）。
输出日志格式与 GP 相同，供 analyze_e6.py 走同一四格 / 同数对照 / 经济终点流程。
"""
import argparse
import gzip
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.engine.alphagen_adapter import (
    LoggedPool, PanelCalculator, stockdata_from_period, POOL_CAPACITY,
)
from src.engine.data_loader import load_windows

from sb3_contrib.ppo_mask import MaskablePPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from alphagen.rl.env.wrapper import AlphaEnv  # noqa: E402
from alphagen.rl.policy import LSTMSharedNet  # noqa: E402

OUT_DIR = Path("results/e6_alphagen")


class BudgetCallback(BaseCallback):
    def __init__(self, pool, max_steps, t0, every=2048):
        super().__init__()
        self.pool, self.max_steps, self.t0, self.every = pool, max_steps, t0, every
        self.trace = []

    def _on_step(self) -> bool:
        n = self.num_timesteps
        if n % self.every == 0:
            fits = [x["fit_raw" if self.pool.mode != "incremental" else "fit_inc"]
                    for x in self.pool.log[-2000:] if x["status"] == "valid"]
            rec = {"steps": n, "valid": self.pool.n_valid, "proposals": self.pool.n_proposals,
                   "recent_mean_fit": float(np.mean(fits)) if fits else None,
                   "t": time.time() - self.t0}
            self.trace.append(rec)
            print(f"  steps={n:7d} valid={rec['valid']:5d} proposals={rec['proposals']:6d} "
                  f"recent_fit={rec['recent_mean_fit']} t={rec['t']:.0f}s", flush=True)
        return self.pool.n_valid < self.pool.budget and n < self.max_steps


def run(mode, seed, train, val, test_end, budget, max_steps, max_stocks, device, out_dir=OUT_DIR):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    name = f"{mode}_seed{seed}_{train[0]}_{val[1]}"
    print(f"\n=== E6 AlphaGen reward={mode} seed={seed} budget={budget} "
          f"train={train} val={val} device={device} ===", flush=True)

    data, _, stocks = load_windows(*train, *val, max_stocks=max_stocks, test_end=test_end)
    tr = data["train"]
    dev = torch.device(device)
    sd = stockdata_from_period(tr, dev)
    calc = PanelCalculator(sd, tr["fwd"], tr["mask"])
    pool = LoggedPool(mode, tr, sd, calc, budget, dev)
    env = AlphaEnv(pool=pool, device=dev, print_expr=False)

    model = MaskablePPO(
        "MlpPolicy", env,
        policy_kwargs=dict(
            features_extractor_class=LSTMSharedNet,
            features_extractor_kwargs=dict(n_layers=2, d_model=128, dropout=0.1, device=dev),
        ),
        gamma=1., ent_coef=0.01, batch_size=128,
        device=dev, verbose=0, seed=seed,
    )
    t0 = time.time()
    cb = BudgetCallback(pool, max_steps, t0)
    model.learn(total_timesteps=max_steps, callback=cb)
    elapsed = time.time() - t0

    stats = {s: sum(1 for x in pool.log if x["status"] == s)
             for s in ["valid", "degenerate", "invalid", "dup_expr", "dup_signal", "over_budget"]}
    print(f"  完成 {elapsed:.0f}s steps={model.num_timesteps} {stats}", flush=True)
    native_pool = [{"expr": "ag:" + str(e), "weight": float(w)}
                   for e, w in zip(pool.exprs[:pool.size], pool.weights)] if mode == "native" else None
    meta = {
        "generator": "alphagen_ppo", "search_mode": mode, "seed": seed,
        "train": train, "val": val, "test_end": test_end, "budget": budget,
        "max_steps": max_steps, "steps_run": int(model.num_timesteps),
        "max_stocks": max_stocks, "n_stocks": len(stocks), "pool_capacity": POOL_CAPACITY,
        "elapsed_s": elapsed, "proposals": pool.n_proposals, "status_counts": stats,
        "trace": cb.trace, "native_pool": native_pool, "device": device,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / f"{name}.json.gz", "wt") as f:
        json.dump({"meta": meta, "log": pool.log}, f, ensure_ascii=False, default=float)
    print(f"  已保存 {out_dir / (name + '.json.gz')}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["raw_ic", "incremental", "native"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", nargs=2, default=["20170101", "20191231"])
    ap.add_argument("--val", nargs=2, default=["20200101", "20201231"])
    ap.add_argument("--test-end", default="20211231")
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--max-steps", type=int, default=250_000)
    ap.add_argument("--max-stocks", type=int, default=800)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    a = ap.parse_args()
    run(a.mode, a.seed, tuple(a.train), tuple(a.val), a.test_end, a.budget,
        a.max_steps, a.max_stocks, a.device, Path(a.out_dir))


if __name__ == "__main__":
    main()
