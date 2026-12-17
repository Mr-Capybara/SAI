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
    # 只有 suspend_type == 'S' 才是停牌，'R' 是复牌
    suspend_s = suspend[suspend["suspend_type"] == "S"].copy()
    suspend_s["is_suspended"] = True
    panel = panel.merge(
        suspend_s[["ts_code", "trade_date", "is_suspended"]].drop_duplicates(),
        on=["ts_code", "trade_date"], how="left",
    )
    panel["is_suspended"] = panel["is_suspended"].fillna(False).astype(bool)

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
    # 上市不足 250 个交易日（使用交易日历计数而非自然日）
    all_trade_dates = sorted(panel["trade_date"].unique())
    td_array = np.array(all_trade_dates)
    td_index = {d: i for i, d in enumerate(all_trade_dates)}
    cur_dates_mapped = panel["trade_date"].map(td_index)

    # 用 searchsorted 找上市日在日历中的位置（上市日非交易日时取下一个交易日）
    list_str = panel["list_date"].fillna("19000101").astype(str).values
    list_pos = np.searchsorted(td_array, list_str, side="left").astype(np.int64)
    # 早于数据起始日上市的股票：日历外部分用工作日数近似（略高估上市天数，
    # 只影响 2010 年的新股标记；实验窗口最早从 2015 年开始）
    pre = list_str < td_array[0]
    if pre.any():
        d0 = np.datetime64(pd.Timestamp(str(td_array[0])).date())
        ld = pd.to_datetime(pd.Series(list_str[pre]), format="%Y%m%d", errors="coerce")
        ld = ld.fillna(pd.Timestamp("1900-01-01")).values.astype("datetime64[D]")
        list_pos[pre] = -np.busday_count(ld, d0)
    panel["trading_days_listed"] = cur_dates_mapped.values - list_pos
    panel["is_new"] = panel["trading_days_listed"] < 250

    # --- 9. 可交易性掩码 ---
    # 可入池条件：非 ST、非新股、非停牌
    panel["tradable"] = (
        ~panel["is_st"]
        & ~panel["is_new"]
        & ~panel["is_suspended"]
    )

    # --- 10. 前向收益（5 日 VWAP-to-VWAP，按交易日历对齐）---
    print("=== 计算前向收益 ===")
    # 按交易日历取 T+1（买入）和 T+6（卖出）对应的日期，再按 (ts_code, 日期) 查价。
    # 若股票在该日无行情（停牌/退市），标签为 NaN，不跨越停牌缺口。
    n_td = len(td_array)
    cur_pos = cur_dates_mapped.values.astype(np.int64)
    pos1, pos6 = cur_pos + 1, cur_pos + 6
    panel["entry_date"] = np.where(pos1 < n_td, td_array[np.minimum(pos1, n_td - 1)], None)
    panel["exit_date"] = np.where(pos6 < n_td, td_array[np.minimum(pos6, n_td - 1)], None)

    price = panel[["ts_code", "trade_date", "vwap_adj", "hit_uplimit", "is_suspended"]]
    buy = price.rename(columns={"trade_date": "entry_date", "vwap_adj": "_vwap_in",
                                "hit_uplimit": "_up_in", "is_suspended": "_susp_in"})
    sell = price[["ts_code", "trade_date", "vwap_adj", "is_suspended"]].rename(
        columns={"trade_date": "exit_date", "vwap_adj": "_vwap_out", "is_suspended": "_susp_out"})
    panel = panel.merge(buy, on=["ts_code", "entry_date"], how="left")
    panel = panel.merge(sell, on=["ts_code", "exit_date"], how="left")

    ok = ((panel["_vwap_in"] > 0) & (panel["_vwap_out"] > 0)
          & (panel["_susp_in"] != True) & (panel["_susp_out"] != True))
    panel["fwd_ret_5d"] = np.where(ok, panel["_vwap_out"] / panel["_vwap_in"] - 1, np.nan)

    # 可买入 = tradable 且 T+1 日有行情、未停牌、未涨停
    panel["buyable"] = (panel["tradable"] & panel["_vwap_in"].notna()
                        & (panel["_susp_in"] != True) & (panel["_up_in"] != True))
    panel.drop(columns=["_vwap_in", "_vwap_out", "_up_in", "_susp_in", "_susp_out"],
               inplace=True)

    print(f"  fwd_ret_5d 覆盖率: {panel['fwd_ret_5d'].notna().mean():.2%}")
    print(f"  buyable 比例: {panel['buyable'].mean():.2%}")

    # --- 11. 申万行业映射 ---
    print("=== 行业映射 ===")
    sw_members_path = RAW_DIR / "sw_industry_members.parquet"
    if sw_members_path.exists():
        sw = pd.read_parquet(sw_members_path)
        # 列: l1_code, l1_name, ts_code, name, in_date, out_date, is_new
        # 已知局限：index_member_all 仅返回当前归属（is_new='N' 返回空），
        # 每只股票一条记录，无法做时点行业。此处用最新归属并在论文中说明。
        # 行业目前只用于描述性分析，不进入基准池或适应度。
        sw_latest = (sw.drop_duplicates(["ts_code", "l1_code", "in_date"])
                       .sort_values("in_date").groupby("ts_code").last().reset_index())
        panel = panel.merge(
            sw_latest[["ts_code", "l1_code"]].rename(columns={"l1_code": "sw_industry"}),
            on="ts_code", how="left",
        )
        print(f"  行业覆盖率: {panel['sw_industry'].notna().mean():.2%}（最新归属，非时点）")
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
