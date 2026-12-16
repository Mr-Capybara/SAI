"""
将 raw 目录下的逐日 parquet 文件合并为面板数据（panel），
并计算后复权价、VWAP、可交易性掩码、ST 标记等。

用法：
    python src/data/build_panel.py

输出：data_store/processed/panel.parquet
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data_store" / "raw"
OUT_DIR = Path(__file__).resolve().parents[2] / "data_store" / "processed"


def load_daily_dir(api_name: str) -> pd.DataFrame:
    """读取某个接口的全部逐日 parquet，合并为一个 DataFrame。"""
    d = RAW_DIR / api_name
    if not d.exists():
        sys.exit(f"目录不存在: {d}")
    files = sorted(d.glob("*.parquet"))
    if not files:
        sys.exit(f"目录为空: {d}")
    print(f"  {api_name}: 读取 {len(files)} 个文件 ...")
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    print(f"  {api_name}: {len(df)} 行")
    return df


def build_st_mask(raw_dir: Path) -> pd.DataFrame:
    """
    从 namechange 或 stock_basic 构建 ST 标记。
    返回 DataFrame: ts_code, trade_date, is_st
    """
    nc_path = raw_dir / "namechange.parquet"
    if nc_path.exists():
        nc = pd.read_parquet(nc_path)
        # ST 相关的 name 包含 "ST" 字样
        nc["is_st"] = nc["name"].str.contains("ST", case=False, na=False)
        st_records = nc[nc["is_st"]][["ts_code", "start_date", "end_date"]].copy()
        st_records["end_date"] = st_records["end_date"].fillna("20991231")
        return st_records
    else:
        print("  [WARN] namechange.parquet 不存在，ST 标记不可用")
        return pd.DataFrame(columns=["ts_code", "start_date", "end_date"])


def mark_st(panel: pd.DataFrame, st_records: pd.DataFrame) -> pd.Series:
    """根据 ST 记录在 panel 上标记 is_st（向量化实现）。"""
    # 把 ST 区间展开成 (ts_code, trade_date) 对再 merge
    # 先对 panel 和 st_records 分别按 ts_code 分组处理
    panel_dates = panel[["ts_code", "trade_date"]].copy()
    panel_dates["_idx"] = panel_dates.index

    # 用 merge + between 的方式：先 merge on ts_code，再过滤日期
    merged = panel_dates.merge(st_records, on="ts_code", how="inner")
    in_range = (
        (merged["trade_date"] >= merged["start_date"])
        & (merged["trade_date"] <= merged["end_date"])
    )
    st_indices = merged.loc[in_range, "_idx"].unique()

    is_st = pd.Series(False, index=panel.index)
    is_st.iloc[st_indices] = True
    return is_st


# PLACEHOLDER_BUILD_PANEL


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- 1. 合并日线数据 ---
    print("=== 合并 daily ===")
    daily = load_daily_dir("daily")

    print("=== 合并 adj_factor ===")
    adj = load_daily_dir("adj_factor")

    print("=== 合并 daily_basic ===")
    basic = load_daily_dir("daily_basic")

    # --- 2. 合并为面板 ---
    print("=== 构建面板 ===")
    panel = daily.merge(adj[["ts_code", "trade_date", "adj_factor"]],
                        on=["ts_code", "trade_date"], how="left")
    panel = panel.merge(basic, on=["ts_code", "trade_date"], how="left")

    # --- 3. 后复权价 ---
    for col in ["open", "high", "low", "close"]:
        panel[f"{col}_adj"] = panel[col] * panel["adj_factor"]

    # --- 4. VWAP ---
    # amount 单位：千元；vol 单位：手（100股）
    # VWAP = amount * 1000 / (vol * 100)
    panel["vwap"] = np.where(
        panel["vol"] > 0,
        panel["amount"] * 1000 / (panel["vol"] * 100),
        panel["close"],  # 无成交量时用收盘价
    )
    panel["vwap_adj"] = panel["vwap"] * panel["adj_factor"]

    # --- 5. 涨跌停 ---
    print("=== 合并 stk_limit ===")
    stk_limit = load_daily_dir("stk_limit")
    panel = panel.merge(stk_limit[["ts_code", "trade_date", "up_limit", "down_limit"]],
                        on=["ts_code", "trade_date"], how="left")
    # 标记：收盘价触及涨停/跌停
    panel["hit_uplimit"] = (panel["close"] >= panel["up_limit"] - 0.001)
    panel["hit_downlimit"] = (panel["close"] <= panel["down_limit"] + 0.001)

    # --- 6. 停牌 ---
    print("=== 合并 suspend_d ===")
    suspend = load_daily_dir("suspend_d")
    suspend["is_suspended"] = True
    panel = panel.merge(
        suspend[["ts_code", "trade_date", "is_suspended"]].drop_duplicates(),
        on=["ts_code", "trade_date"], how="left",
    )
    panel["is_suspended"] = panel["is_suspended"].fillna(False)

    # --- 7. ST 标记 ---
    print("=== ST 标记 ===")
    st_records = build_st_mask(RAW_DIR)
    if len(st_records) > 0:
        panel["is_st"] = mark_st(panel, st_records)
    else:
        panel["is_st"] = False

    # --- 8. 上市信息 ---
    print("=== 上市信息 ===")
    stock_info = pd.read_parquet(RAW_DIR / "stock_basic.parquet")
    panel = panel.merge(
        stock_info[["ts_code", "list_date", "delist_date"]],
        on="ts_code", how="left",
    )
    # 上市不足 250 日
    panel["days_listed"] = (
        pd.to_datetime(panel["trade_date"]) - pd.to_datetime(panel["list_date"])
    ).dt.days
    panel["is_new"] = panel["days_listed"] < 250

    # --- 9. 可交易性掩码 ---
    # 可入池条件：非 ST、非新股、非停牌
    panel["tradable"] = (
        ~panel["is_st"]
        & ~panel["is_new"]
        & ~panel["is_suspended"]
    )

    # --- 10. 前向收益（5 日 VWAP-to-VWAP）---
    print("=== 计算前向收益 ===")
    # 按股票分组，用 shift 计算 T+1 到 T+6 的 VWAP 收益
    panel.sort_values(["ts_code", "trade_date"], inplace=True)
    grouped = panel.groupby("ts_code")

    # T+1 日的 VWAP（买入价）
    panel["vwap_adj_next1"] = grouped["vwap_adj"].shift(-1)
    # T+6 日的 VWAP（卖出价，持有 5 天）
    panel["vwap_adj_next6"] = grouped["vwap_adj"].shift(-6)
    # 5 日前向收益
    panel["fwd_ret_5d"] = np.where(
        panel["vwap_adj_next1"] > 0,
        panel["vwap_adj_next6"] / panel["vwap_adj_next1"] - 1,
        np.nan,
    )
    panel.drop(columns=["vwap_adj_next1", "vwap_adj_next6"], inplace=True)

    # T+1 日涨停标记（不可买入）
    panel["next1_hit_uplimit"] = grouped["hit_uplimit"].shift(-1)
    # 可买入 = tradable 且 T+1 日未涨停
    panel["buyable"] = panel["tradable"] & (panel["next1_hit_uplimit"] != True)
    panel.drop(columns=["next1_hit_uplimit"], inplace=True)

    print(f"  fwd_ret_5d 覆盖率: {panel['fwd_ret_5d'].notna().mean():.2%}")
    print(f"  buyable 比例: {panel['buyable'].mean():.2%}")

    # --- 11. 申万行业映射 ---
    print("=== 行业映射 ===")
    sw_members_path = RAW_DIR / "sw_industry_members.parquet"
    if sw_members_path.exists():
        sw = pd.read_parquet(sw_members_path)
        # sw 有 index_code, con_code, in_date, out_date, is_new
        # 需要将 con_code 映射到 ts_code 格式
        # 对每条 panel 记录找到对应日期的行业
        sw = sw.rename(columns={"con_code": "ts_code"})
        sw["out_date"] = sw["out_date"].fillna("20991231")
        # 简化：只取最新行业归属
        sw_latest = sw.sort_values("in_date").groupby("ts_code").last().reset_index()
        panel = panel.merge(
            sw_latest[["ts_code", "index_code"]].rename(columns={"index_code": "sw_industry"}),
            on="ts_code", how="left",
        )
        print(f"  行业覆盖率: {panel['sw_industry'].notna().mean():.2%}")
    else:
        panel["sw_industry"] = np.nan
        print("  [WARN] 行业成分数据不存在")

    # --- 12. 排序和保存 ---
    panel.sort_values(["trade_date", "ts_code"], inplace=True)
    panel.reset_index(drop=True, inplace=True)

    out_path = OUT_DIR / "panel.parquet"
    panel.to_parquet(out_path, index=False)
    print(f"\n=== 面板已保存: {out_path} ===")
    print(f"  形状: {panel.shape}")
    print(f"  日期范围: {panel['trade_date'].min()} ~ {panel['trade_date'].max()}")
    print(f"  股票数: {panel['ts_code'].nunique()}")
    print(f"  tradable 比例: {panel['tradable'].mean():.2%}")


if __name__ == "__main__":
    main()
