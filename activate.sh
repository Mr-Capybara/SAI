#!/bin/bash
# 激活 SAI 项目环境
# 用法: source activate.sh

export PATH="/sdd/yinzehua/miniconda3/bin:$PATH"
source activate /sdd/yinzehua/envs/sai 2>/dev/null || conda activate /sdd/yinzehua/envs/sai
source ~/.config/tushare/env.sh

# 把项目根目录加入 PYTHONPATH
export PYTHONPATH="/home/yinzehua/project/SAI:$PYTHONPATH"
export SAI_DATA="/sdd/yinzehua/data"

echo "SAI 环境已激活"
echo "  Python: $(which python)"
echo "  TUSHARE_TOKEN: 已设置"
echo "  数据目录: $SAI_DATA"
