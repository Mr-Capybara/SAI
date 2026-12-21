"""
AlphaGen 适配层：让原版 AlphaGen（MaskablePPO + LSTM 策略、逆波兰 token 语法、
线性因子池奖励）运行在本项目的数据、股票池、标签和评价接口上。

不修改第三方源码。AlphaGen 原本通过 alphagen_qlib.stock_data 读取 qlib 数据目录；
这里在导入 alphagen 之前，用本模块的 StockData / FeatureType 替换该模块。
输入特征与 GP 相同（8 个），算子集、动作空间、策略网络和 PPO 超参数保持 AlphaGen 原样。

三种奖励（其余完全相同）：
  native      : AlphaGen 原生线性因子池奖励（MseAlphaPool，容量 20）
  raw_ic      : 与 GP 相同的单因子分数 |ICIR| − 惩罚
  incremental : 与 GP 相同的偏秩增量分数 |ICIR_partial| − 惩罚
三种奖励下，每个新出现的有效表达式都按 GP 的格式记录两种训练分数，供四格离线分析。
预算与 GP 一致：按去重后的有效表达式数计费，达到预算即停止训练。
"""
import sys
import types
from enum import IntEnum

import numpy as np
import torch

AG_ROOT = "/sdd/yinzehua/third_party/alphagen"
FEATURE_INPUTS = ["open_adj", "close_adj", "high_adj", "low_adj",
                  "vol", "amount", "turnover_rate_f", "total_mv"]
POOL_CAPACITY = 20
INVALID_REWARD = 0.0     # 非法/退化/重复表达式的奖励（与 AlphaGen 对 NaN 奖励的处理一致）


class FeatureType(IntEnum):
    OPEN = 0
    CLOSE = 1
    HIGH = 2
    LOW = 3
    VOLUME = 4
    AMOUNT = 5
    TURNOVER = 6
    MV = 7


class StockData:
    """AlphaGen 表达式求值所需的最小数据接口。data: (预热 + 目标期天数, 特征, 股票)。"""

    def __init__(self, data: torch.Tensor, max_backtrack_days: int, device):
        self.data = data
        self.max_backtrack_days = max_backtrack_days
        self.max_future_days = 0
        self.device = device

    @property
    def n_days(self) -> int:
        return self.data.shape[0] - self.max_backtrack_days - self.max_future_days

    @property
    def n_stocks(self) -> int:
        return self.data.shape[-1]

    @property
    def n_features(self) -> int:
        return self.data.shape[1]


def _install_stub():
    if "alphagen_qlib.stock_data" in sys.modules:
        return
    mod = types.ModuleType("alphagen_qlib.stock_data")
    mod.FeatureType = FeatureType
    mod.StockData = StockData
    pkg = types.ModuleType("alphagen_qlib")
    pkg.__path__ = []
    pkg.stock_data = mod
    sys.modules["alphagen_qlib"] = pkg
    sys.modules["alphagen_qlib.stock_data"] = mod
    # 追加到末尾：AlphaGen 仓库根目录里有 gp.py、gplearn/ 等，不能遮蔽本环境的包
    if AG_ROOT not in sys.path:
        sys.path.append(AG_ROOT)


_install_stub()

from alphagen.data.expression import (  # noqa: E402
    Expression, Operator, Operators, OutOfDataRangeError, DeltaTime,
)
from alphagen.data.parser import ExpressionParser  # noqa: E402
from alphagen.data.calculator import TensorAlphaCalculator  # noqa: E402
from alphagen.models.linear_alpha_pool import MseAlphaPool  # noqa: E402
from alphagen.utils.pytorch_utils import normalize_by_day  # noqa: E402

_PARSER = ExpressionParser(Operators)


# ---------------------------------------------------------------------------
# 数据与表达式求值
# ---------------------------------------------------------------------------

def stockdata_from_period(period, device="cpu") -> StockData:
    """把 data_loader 的一个期间（带预热的 inputs_full）转为 AlphaGen StockData。"""
    keep = period["keep"]
    nb = int((~keep).sum())
    assert bool(keep[nb:].all()), "目标期必须是 inputs_full 的连续后缀"
    x = torch.stack([period["inputs_full"][n] for n in FEATURE_INPUTS], dim=1)
    return StockData(x.to(device).float(), nb, device)


_SD_CACHE = []   # [(period, StockData)]，按对象身份缓存最近几个期间


def _cached_stockdata(period):
    for p, sd in _SD_CACHE:
        if p is period:
            return sd
    sd = stockdata_from_period(period, "cpu")
    _SD_CACHE.append((period, sd))
    if len(_SD_CACHE) > 4:
        _SD_CACHE.pop(0)
    return sd


def to_numpy_signal(t: torch.Tensor):
    """与 data_loader.eval_on 相同的合法性检查：有限值比例 < 10% 视为无效。"""
    if t is None or t.ndim != 2:
        return None
    v = t.detach().cpu().numpy().astype(np.float32)
    v[~np.isfinite(v)] = np.nan
    if np.isfinite(v).mean() < 0.1:
        return None
    return v


def parse_ag(expr_str: str) -> Expression:
    return _PARSER.parse(expr_str)


def eval_ag_expr(expr_str: str, period):
    """在一个期间上求值 AlphaGen 表达式文本，返回 (目标期天数, 股票) 的 numpy；失败返回 None。"""
    try:
        e = parse_ag(expr_str)
        with torch.no_grad():
            return to_numpy_signal(e.evaluate(_cached_stockdata(period)))
    except Exception:
        return None


def count_nodes(e) -> int:
    """节点数（运算符、特征、常数、时间窗各计 1），对应 GP 的 len(individual)。"""
    if isinstance(e, Operator):
        return 1 + sum(count_nodes(o) for o in e.operands)
    return 1


# ---------------------------------------------------------------------------
# 原生奖励使用的计算器（与 AlphaGen QLibStockDataCalculator 相同的口径）
# ---------------------------------------------------------------------------

class PanelCalculator(TensorAlphaCalculator):
    def __init__(self, data: StockData, fwd: torch.Tensor, mask: torch.Tensor, cache_size=64):
        target = torch.where(mask, fwd, torch.full_like(fwd, float("nan")))
        super().__init__(normalize_by_day(target.to(data.device).float()))
        self.data = data
        self._cache = {}
        self._cache_size = cache_size

    def put(self, key: str, raw: torch.Tensor):
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = normalize_by_day(raw)

    def evaluate_alpha(self, expr: Expression) -> torch.Tensor:
        k = str(expr)
        if k not in self._cache:
            self.put(k, expr.evaluate(self.data))
        return self._cache[k]

    @property
    def n_days(self) -> int:
        return self.data.n_days


# ---------------------------------------------------------------------------
# 记录全部候选、按模式返回奖励的因子池
# ---------------------------------------------------------------------------

class LoggedPool(MseAlphaPool):
    def __init__(self, mode, period, data: StockData, calculator, budget, device):
        super().__init__(capacity=POOL_CAPACITY, calculator=calculator,
                         ic_lower_bound=None, l1_alpha=5e-3, device=device)
        from src.engine.run_e1 import score_period, fitness_from, signal_hash
        self._score_period, self._fitness_from, self._signal_hash = score_period, fitness_from, signal_hash
        self.mode = mode
        self.period = period
        self.data = data
        self.budget = budget
        self.by_expr = {}
        self.by_signal = {}
        self.log = []
        self.n_valid = 0
        self.n_proposals = 0
        self._score_cache = {}

    def _log_new(self, expr: Expression, key: str):
        """首次出现的表达式：求值、按数值信号去重、计算两种训练分数。返回 (状态, 本模式分数)。"""
        try:
            with torch.no_grad():
                raw = expr.evaluate(self.data)
        except Exception:
            raw = None
        fv = to_numpy_signal(raw)
        if fv is None:
            self.by_expr[key] = None
            self.log.append({"expr": key, "status": "invalid"})
            return "invalid", None
        sig = self._signal_hash(fv)
        if sig in self.by_signal:
            self.by_expr[key] = None
            self.log.append({"expr": key, "status": "dup_signal", "same_as": self.by_signal[sig]})
            return "dup_signal", None
        if self.mode == "native":
            self.calculator.put(str(expr), raw)   # 原生池奖励复用这次求值
        sc = self._score_period(fv, self.period, self._score_cache)
        nodes = count_nodes(expr)
        f_raw = self._fitness_from(sc, nodes, "raw_ic")
        f_inc = self._fitness_from(sc, nodes, "incremental")
        fit = f_inc if self.mode == "incremental" else f_raw
        status = "valid" if fit > -900 else "degenerate"
        self.by_expr[key] = fit
        self.by_signal[sig] = key
        if status == "valid":
            self.n_valid += 1
        self.log.append({"expr": key, "status": status, "nodes": nodes,
                         "fit_raw": f_raw, "fit_inc": f_inc, **sc})
        return status, fit

    def try_new_expr(self, expr: Expression) -> float:
        self.n_proposals += 1
        key = "ag:" + str(expr)
        if key in self.by_expr:
            self.log.append({"expr": key, "status": "dup_expr"})
            status, fit = "dup_expr", None
        elif self.n_valid >= self.budget:
            self.log.append({"expr": key, "status": "over_budget"})
            status, fit = "over_budget", None
        else:
            status, fit = self._log_new(expr, key)

        if self.mode == "native":
            try:
                return float(super().try_new_expr(expr))
            except (OutOfDataRangeError, Exception):
                return 0.0
        if status == "valid":
            return float(fit)
        return INVALID_REWARD
