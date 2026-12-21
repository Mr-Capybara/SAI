# E10 因子案例（GP 裸 IC 搜索池，同一批候选只换排序）

## 汇总（全部窗口 × 种子，前 10 个送审因子）

| 排序 | 训练期裸 IC 均值 | 训练期增量 IC 均值 | 增量/裸 | 存量库 R² | 最大 |ρ| | 验证期 FM t | 入选率 |
|---|---|---|---|---|---|---|---|
| raw | 0.0699 | 0.0341 | 0.53 | 0.344 | 0.376 | 1.36 | 11.0% |
| inc | 0.0620 | 0.0361 | 0.59 | 0.470 | 0.453 | 2.30 | 26.7% |

## 每个测试年 seed=42 的前 3 个送审因子

### 测试年 2019

| 排序 | 表达式 | 裸 IC | 增量 IC | 存量库 R² | 最相关存量因子 (ρ) | 验证 t | 入选 |
|---|---|---|---|---|---|---|---|
| raw | `TsStd(CsZscore(Mul(TsRank(total_mv, W10), Mul(turnover_rate_f, Mul(turnover_rate_f, amount)))), WId(W10))` | -0.096 | -0.037 | +0.40 | turnover (+0.44) | +3.7 | ✓ |
| raw | `TsStd(CsZscore(Mul(TsRank(TsRank(low_adj, W5), WId(W40)), Mul(Abs(turnover_rate_f), Mul(turnover_rate_f, amount)))), WId(WId(W10)))` | -0.094 | -0.036 | +0.38 | turnover (+0.42) | +3.1 | ✓ |
| raw | `TsStd(CsZscore(Mul(CsRank(close_adj), Mul(turnover_rate_f, Mul(turnover_rate_f, amount)))), WId(W10))` | -0.084 | -0.032 | +0.31 | turnover (+0.39) | +2.8 |  |
| inc | `TsCorr(CsScale(total_mv), CsScale(amount), WId(W10))` | -0.062 | -0.038 | +0.24 | turnover (+0.28) | +2.5 |  |
| inc | `TsCorr(CsScale(total_mv), Mul(turnover_rate_f, amount), WId(W10))` | -0.062 | -0.037 | +0.27 | turnover (+0.30) | +3.0 |  |
| inc | `CsScale(Mul(TsStd(TsMax(Abs(vol), W20), WId(W40)), amount))` | -0.078 | -0.041 | +0.65 | log_mv (+0.53) | +0.9 |  |

### 测试年 2020

| 排序 | 表达式 | 裸 IC | 增量 IC | 存量库 R² | 最相关存量因子 (ρ) | 验证 t | 入选 |
|---|---|---|---|---|---|---|---|
| raw | `TsMean(TsCorr(Sub(high_adj, TsCorr(close_adj, vol, WId(W5))), CsZscore(amount), WId(W5)), WId(W10))` | -0.074 | -0.042 | +0.22 | turnover_20d (+0.36) | +2.2 |  |
| raw | `TsMean(TsCorr(Sub(high_adj, TsCorr(close_adj, vol, WId(W5))), CsZscore(amount), WId(WId(W5))), WId(W20))` | -0.075 | -0.039 | +0.27 | turnover_20d (+0.44) | +2.3 |  |
| raw | `TsMean(TsCorr(Sub(high_adj, TsCorr(close_adj, vol, WId(W5))), CsZscore(amount), WId(W5)), WId(WId(W5)))` | -0.066 | -0.038 | +0.18 | turnover_20d (+0.29) | +2.2 |  |
| inc | `TsMean(TsCorr(Sub(high_adj, TsCorr(close_adj, vol, WId(W5))), amount, WId(W5)), WId(W10))` | -0.072 | -0.044 | +0.19 | turnover_20d (+0.33) | +1.6 |  |
| inc | `TsMean(TsCorr(Sub(high_adj, TsCorr(close_adj, vol, WId(W5))), Log(Mul(low_adj, vol)), W5), WId(W5))` | -0.065 | -0.040 | +0.15 | turnover_20d (+0.27) | +1.8 |  |
| inc | `TsMean(TsCorr(Sub(high_adj, TsCorr(close_adj, vol, WId(W5))), CsZscore(amount), WId(W5)), WId(W10))` | -0.074 | -0.042 | +0.22 | turnover_20d (+0.36) | +2.2 |  |

### 测试年 2021

| 排序 | 表达式 | 裸 IC | 增量 IC | 存量库 R² | 最相关存量因子 (ρ) | 验证 t | 入选 |
|---|---|---|---|---|---|---|---|
| raw | `TsCorr(high_adj, CsZscore(CsZscore(amount)), WId(W10))` | -0.069 | -0.034 | +0.28 | turnover (+0.35) | +2.1 |  |
| raw | `TsCorr(high_adj, CsZscore(Mul(amount, turnover_rate_f)), WId(W10))` | -0.069 | -0.029 | +0.36 | turnover (+0.43) | +1.9 |  |
| raw | `TsCorr(high_adj, CsRank(CsZscore(Mul(total_mv, amount))), W10)` | -0.064 | -0.032 | +0.27 | turnover (+0.33) | +1.2 |  |
| inc | `TsCorr(high_adj, Div(vol, TsStd(TsMin(close_adj, W5), WId(W40))), W10)` | -0.060 | -0.041 | +0.22 | turnover (+0.22) | +2.8 |  |
| inc | `TsCorr(high_adj, amount, W10)` | -0.066 | -0.038 | +0.28 | turnover (+0.30) | +2.8 |  |
| inc | `TsCorr(high_adj, Sub(TsRank(Log(total_mv), WId(W60)), Sub(Log(amount), CsScale(high_adj))), W10)` | +0.070 | +0.042 | +0.27 | turnover (-0.29) | +3.5 | ✓ |

### 测试年 2022

| 排序 | 表达式 | 裸 IC | 增量 IC | 存量库 R² | 最相关存量因子 (ρ) | 验证 t | 入选 |
|---|---|---|---|---|---|---|---|
| raw | `CsZscore(Sign(TsMax(Sub(close_adj, open_adj), WId(W20))))` | +0.032 | — | — | vol_20d (+0.03) | — |  |
| raw | `TsCorr(amount, CsZscore(CsZscore(Add(CsZscore(total_mv), Add(vol, total_mv)))), WId(W20))` | -0.070 | -0.042 | +0.30 | turnover_20d (+0.38) | +0.6 |  |
| raw | `CsZscore(TsMax(CsScale(Mul(amount, vol)), WId(W40)))` | -0.056 | -0.037 | +0.43 | log_mv (+0.37) | — |  |
| inc | `CsZscore(TsMax(Mul(vol, high_adj), WId(WId(W20))))` | -0.037 | -0.025 | +0.31 | log_mv (+0.36) | — |  |
| inc | `Add(amount, total_mv)` | +0.000 | -0.030 | +0.99 | log_mv (+0.99) | +1.3 |  |
| inc | `TsCorr(amount, Add(amount, total_mv), W20)` | -0.070 | -0.035 | +0.59 | turnover_20d (+0.64) | +2.4 |  |

### 测试年 2023

| 排序 | 表达式 | 裸 IC | 增量 IC | 存量库 R² | 最相关存量因子 (ρ) | 验证 t | 入选 |
|---|---|---|---|---|---|---|---|
| raw | `TsStd(Mul(Neg(Mul(vol, high_adj)), vol), WId(WId(W40)))` | -0.052 | -0.035 | +0.27 | log_mv (+0.26) | +2.6 |  |
| raw | `TsStd(Mul(amount, Mul(total_mv, vol)), WId(WId(WId(WId(W40)))))` | -0.051 | -0.045 | +0.55 | log_mv (+0.56) | +1.5 |  |
| raw | `TsStd(Mul(amount, vol), WId(W40))` | -0.059 | -0.041 | +0.45 | log_mv (+0.35) | +1.4 |  |
| inc | `TsMax(amount, WId(WId(WId(WId(W20)))))` | -0.047 | -0.031 | +0.74 | log_mv (+0.54) | +5.4 | ✓ |
| inc | `TsStd(Mul(amount, Mul(amount, amount)), WId(W40))` | -0.042 | -0.034 | +0.62 | log_mv (+0.42) | +4.4 | ✓ |
| inc | `TsStd(Mul(amount, TsMean(total_mv, W20)), WId(WId(W40)))` | -0.031 | -0.036 | +0.89 | log_mv (+0.88) | +2.0 |  |

### 测试年 2024

| 排序 | 表达式 | 裸 IC | 增量 IC | 存量库 R² | 最相关存量因子 (ρ) | 验证 t | 入选 |
|---|---|---|---|---|---|---|---|
| raw | `Mul(CsScale(TsMax(CsScale(low_adj), WId(W5))), vol)` | -0.055 | -0.031 | +0.32 | log_mv (+0.35) | -0.9 |  |
| raw | `Mul(CsScale(TsMax(CsScale(low_adj), WId(W5))), TsDelay(vol, WId(W20)))` | -0.055 | -0.030 | +0.25 | log_mv (+0.34) | -0.0 |  |
| raw | `TsStd(Add(TsDelay(vol, W60), amount), WId(W20))` | -0.061 | -0.032 | +0.47 | log_mv (+0.42) | -1.4 |  |
| inc | `TsMax(amount, WId(WId(W20)))` | -0.058 | -0.034 | +0.73 | log_mv (+0.54) | +1.7 |  |
| inc | `Add(Div(total_mv, turnover_rate_f), amount)` | -0.017 | -0.037 | +0.93 | log_mv (+0.94) | +0.6 |  |
| inc | `TsMean(Neg(Mul(turnover_rate_f, amount)), W20)` | +0.058 | +0.029 | +0.86 | turnover_20d (-0.76) | +2.2 |  |

### 测试年 2025

| 排序 | 表达式 | 裸 IC | 增量 IC | 存量库 R² | 最相关存量因子 (ρ) | 验证 t | 入选 |
|---|---|---|---|---|---|---|---|
| raw | `TsStd(CsScale(Add(TsMin(close_adj, W40), Mul(amount, turnover_rate_f))), WId(W20))` | -0.166 | -0.063 | +0.70 | vol_20d (+0.59) | — |  |
| raw | `TsStd(CsScale(CsScale(Add(TsMin(high_adj, W20), CsZscore(turnover_rate_f)))), WId(W20))` | -0.148 | -0.087 | +0.31 | vol_20d (+0.34) | — |  |
| raw | `TsStd(CsScale(CsScale(Add(TsMin(high_adj, W20), amount))), WId(W20))` | -0.182 | -0.055 | +0.60 | vol_20d (+0.42) | — |  |
| inc | `TsStd(CsScale(Add(TsMin(close_adj, WId(W5)), amount)), W20)` | -0.207 | -0.078 | +0.69 | log_mv (+0.54) | — |  |
| inc | `TsStd(CsScale(CsScale(Add(TsMin(high_adj, W20), CsZscore(turnover_rate_f)))), WId(W20))` | -0.148 | -0.087 | +0.31 | vol_20d (+0.34) | — |  |
| inc | `TsStd(CsScale(Add(Add(TsMin(close_adj, W40), Mul(amount, turnover_rate_f)), amount)), W20)` | -0.178 | -0.066 | +0.68 | vol_20d (+0.56) | — |  |