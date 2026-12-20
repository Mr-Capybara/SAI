"""
E5 跨生成算法迁移：轻量策略梯度（REINFORCE）表达式生成器。

同一评价接口（score_period + fitness_from）接到一个简单的策略梯度生成器：
策略在带类型的表达式语法上逐节点采样（同一套 gp_engine 原语集），
奖励为 raw IC 或偏秩增量适应度。

对每个 (窗口, 种子)：
  - 用 raw 奖励训练一个 RL 生成器 → 候选池 R
  - 用增量奖励训练一个 RL 生成器 → 候选池 I
  - 同 E1 四格：R×{fit_raw, fit_inc} → 格①②；I×{fit_raw, fit_inc} → 格③④
  - 共用准入与 D_t 评价
"""
import sys, os
sys.path.insert(0, "/home/yinzehua/project/SAI")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json, math, random, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from deap import gp as deap_gp

from src.engine.data_loader import load_windows, eval_on
from src.engine.gp_engine import build_pset, setup_deap
from src.engine import analyze_e1 as A
from src.engine.run_e1 import score_period, fitness_from, signal_hash

DUP_PENALTY = -0.2
ENT_COEF = 0.05

INPUT_NAMES = ["open_adj", "high_adj", "low_adj", "close_adj",
               "vol", "amount", "turnover_rate_f", "total_mv"]
UNARY = ["Abs", "Log", "Sign", "Neg", "CsRank", "CsZscore", "CsScale"]
WUNARY = ["TsMean", "TsStd", "TsDelta", "TsDelay", "TsRank", "TsMax", "TsMin"]
BINARY = ["Add", "Sub", "Mul", "Div"]
WINDOWS = [5, 10, 20, 40, 60]

# 动作编号: 0..7 终端特征; 8..14 一元; 15..21 带窗一元; 22..25 二元; 26 TsCorr; 27..31 窗口
NA = 32
START = 32


class Policy(nn.Module):
    def __init__(self, emb=16, hid=64):
        super().__init__()
        self.emb = nn.Embedding(NA + 1, emb)
        self.fc1 = nn.Linear(emb + 3, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.head = nn.Linear(hid, NA)

    def forward(self, prev_id, kind, depth_left, used):
        e = self.emb(torch.tensor([int(prev_id)]))
        ctx = torch.tensor([[float(kind), depth_left / 4.0, used / 16.0]])
        x = torch.cat([e, ctx], dim=-1)
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.head(h)[0]


def _sample(policy, prev_id, kind, depth_left, used, allowed, logps, ents):
    logits = policy(prev_id, kind, depth_left, used)
    mask = torch.full((NA,), -1e9)
    mask[allowed] = logits[allowed]
    probs = torch.softmax(mask, -1)
    dist = torch.distributions.Categorical(probs)
    a = dist.sample()
    logps.append(dist.log_prob(a))
    ents.append(dist.entropy())
    return int(a)


def gen_expr(policy, max_depth=4, max_nodes=15):
    logps, ents = [], []
    used = [0]

    def gen_window(prev):
        a = _sample(policy, prev, 1, 0, used[0], list(range(27, 32)), logps, ents)
        used[0] += 1
        return f"WId(W{WINDOWS[a - 27]})"

    def gen_tensor(depth_left, prev):
        u = used[0]
        if depth_left <= 0 or u >= max_nodes - 1:
            allowed = list(range(0, 8))
        else:
            allowed = list(range(0, 27))
        a = _sample(policy, prev, 0, depth_left, u, allowed, logps, ents)
        used[0] += 1
        if a < 8:
            return INPUT_NAMES[a]
        if a < 15:                       # 一元
            ch = gen_tensor(depth_left - 1, a)
            return f"{UNARY[a - 8]}({ch})"
        if a < 22:                       # 带窗一元
            ch = gen_tensor(depth_left - 1, a)
            w = gen_window(a)
            return f"{WUNARY[a - 15]}({ch}, {w})"
        if a < 26:                       # 二元
            c1 = gen_tensor(depth_left - 1, a)
            c2 = gen_tensor(depth_left - 1, a)
            return f"{BINARY[a - 22]}({c1}, {c2})"
        # TsCorr
        c1 = gen_tensor(depth_left - 1, a)
        c2 = gen_tensor(depth_left - 1, a)
        w = gen_window(a)
        return f"TsCorr({c1}, {c2}, {w})"

    expr = gen_tensor(max_depth, START)
    return expr, torch.stack(logps).sum(), torch.stack(ents).mean()


def train_rl(reward_mode, seed, train_win, val_win, test_end,
             budget=2000, max_steps=12000, max_depth=4, max_nodes=15, lr=3e-3,
             max_stocks=800):
    """train_win=(start,end), val_win=(start,end)"""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    data, input_names, stocks = load_windows(*train_win, *val_win,
                                              max_stocks=max_stocks,
                                              test_end=test_end)
    tr = data["train"]
    pset = build_pset(input_names); setup_deap(pset)

    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    baseline = 0.0
    by_expr = {}
    by_signal = {}
    log = []
    cache = {}
    n_valid = 0
    t0 = time.time()

    BATCH = 16
    ep = 0
    batch_logp, batch_r, batch_ent = [], [], []
    while n_valid < budget and ep < max_steps:
        ep += 1
        expr, logp, ent = gen_expr(policy, max_depth=max_depth, max_nodes=max_nodes)
        if expr in by_expr:
            # 重复提议：不再计费，奖励为小负值，促使策略探索新表达式
            log.append({"expr": expr, "status": "dup_expr"})
            reward = DUP_PENALTY
        else:
            try:
                tree = deap_gp.PrimitiveTree.from_string(expr, pset)
                func = deap_gp.compile(tree, pset)
                fv = eval_on(func, tr)
            except Exception:
                fv, tree = None, None
            if fv is None:
                by_expr[expr] = -1.0
                log.append({"expr": expr, "status": "invalid"})
                reward = -1.0
            else:
                sig = signal_hash(fv)
                if sig in by_signal:
                    by_expr[expr] = by_expr[by_signal[sig]]
                    log.append({"expr": expr, "status": "dup_signal", "same_as": by_signal[sig]})
                    reward = DUP_PENALTY
                else:
                    sc = score_period(fv, tr, cache)
                    nodes = len(tree)
                    f_raw = fitness_from(sc, nodes, "raw_ic")
                    f_inc = fitness_from(sc, nodes, "incremental")
                    fit = f_inc if reward_mode == "incremental" else f_raw
                    by_expr[expr], by_signal[sig] = fit, expr
                    status = "valid" if fit > -900 else "degenerate"
                    if status == "valid":
                        n_valid += 1
                    log.append({"expr": expr, "status": status, "nodes": nodes,
                                "fit_raw": f_raw, "fit_inc": f_inc, **sc})
                    reward = fit if status == "valid" else -1.0

        batch_logp.append(logp); batch_r.append(reward); batch_ent.append(ent)
        if len(batch_r) == BATCH:
            r = torch.tensor(batch_r)
            adv = (r - r.mean()) / (r.std() + 1e-6)
            loss = -(torch.stack(batch_logp) * adv).mean() - ENT_COEF * torch.stack(batch_ent).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            batch_logp, batch_r, batch_ent = [], [], []

        if ep % 500 == 0:
            print(f"  [{reward_mode} seed{seed}] step {ep} valid={n_valid} "
                  f"t={time.time()-t0:.0f}s", flush=True)

    elapsed = time.time() - t0
    print(f"  [{reward_mode} seed{seed}] done: valid={n_valid}, "
          f"elapsed={elapsed:.0f}s", flush=True)
    return {"reward_mode": reward_mode, "seed": seed, "elapsed_s": elapsed,
            "n_valid": n_valid, "steps": ep, "log": log}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="raw")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=12000)
    ap.add_argument("--train", nargs=2, default=["20170101", "20191231"])
    ap.add_argument("--val", nargs=2, default=["20200101", "20201231"])
    ap.add_argument("--test-end", default="20211231")
    a = ap.parse_args()
    out = train_rl(a.mode, a.seed, tuple(a.train), tuple(a.val), a.test_end,
                   budget=a.budget, max_steps=a.max_steps)
    import gzip
    nm = f"results/e5_rl/{a.mode}_seed{a.seed}_{a.train[0]}_{a.val[1]}.json.gz"
    os.makedirs("results/e5_rl", exist_ok=True)
    with gzip.open(nm, "wt") as f:
        json.dump(out, f, ensure_ascii=False, default=float)
    print("saved", nm)
