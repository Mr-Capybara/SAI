#!/bin/bash
# 股票池修复后的全部分析流水线。用法: bash scripts/rerun_all_analysis.sh
# 依赖: results/e1_v2/*.json.gz (42) 与 results/e5_rl/*.json.gz (42) 已就绪
set -e
cd /home/yinzehua/project/SAI
PY=/sdd/yinzehua/envs/sai/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "[$(date +%T)] GP 四格"
$PY src/engine/run_analyze_e1_parallel.py > results/e1_v2/analyze.log 2>&1
echo "[$(date +%T)] GP 同数对照"
$PY src/engine/run_matched_control.py > results/e1_v2/matched_control.log 2>&1
echo "[$(date +%T)] GP 经济终点"
$PY src/engine/run_e4_economic.py > results/e1_v2/e4_economic.log 2>&1
echo "[$(date +%T)] GP 准入变体"
$PY src/engine/run_analyze_gate_variants.py > results/e1_v2/analyze_gate.log 2>&1
echo "[$(date +%T)] GP E3 离线消融"
$PY src/engine/run_e3_ablation_offline.py > results/e1_v2/e3_offline.log 2>&1
echo "[$(date +%T)] RL 四格/同数对照/经济终点"
[ "${SKIP_E5:-0}" = 1 ] || $PY src/engine/analyze_e5.py > results/e5_rl/analyze.log 2>&1
echo "[$(date +%T)] 全部完成"
