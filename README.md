# SAI: Symbolic-regression Alpha mining with Incremental validity

基于符号回归的 A 股因子自动挖掘与增量有效性检验。

## 环境

```bash
source activate.sh
```

环境位于 `/sdd/yinzehua/envs/sai`，数据位于 `/sdd/yinzehua/data`（通过 `data_store` 软链接访问）。

## 目录结构

```
SAI/
├── src/
│   ├── data/           # 数据拉取和面板构建
│   ├── factors/        # 基准因子池
│   ├── engine/         # GP 搜索引擎
│   ├── evaluation/     # IC、Fama-MacBeth、回测评估
│   └── pipeline/       # 模拟盘流水线
├── tests/              # 测试
├── notebooks/          # 分析 notebook
├── data_store -> /sdd/yinzehua/data
│   ├── raw/            # Tushare 原始数据（逐日 parquet）
│   └── processed/      # 合并后的面板数据
├── activate.sh         # 环境激活脚本
└── README.md
```

## 数据拉取

```bash
source activate.sh
python src/data/fetch_tushare.py --start 20100104 --end 20261216
python src/data/build_panel.py
```
