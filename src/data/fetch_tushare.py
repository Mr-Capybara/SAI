"""
从 Tushare Pro 拉取 A 股全市场日频数据，按交易日逐日拉取。
按交易日拉取的好处：已退市股票天然包含在内，不需要单独处理幸存者偏差。

用法：
    source ~/.config/tushare/env.sh
    python src/data/fetch_tushare.py --start 20100104 --end 20261216

数据存储在 data_store/raw/ 下，每个接口一个目录，每个交易日一个 parquet 文件。
"""

import argparse
import os
import sys
import time
from pathlib import Path
from datetime import datetime

import pandas as pd
import tushare as ts

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
TOKEN = os.environ.get("TUSHARE_TOKEN")
if not TOKEN:
    sys.exit("请先 source ~/.config/tushare/env.sh 设置 TUSHARE_TOKEN")

RAW_DIR = Path(__file__).resolve().parents[2] / "data_store" / "raw"

# Tushare 接口频率限制（每分钟调用次数上限，保守值）
RATE_LIMIT_PER_MIN = 180
_call_times: list[float] = []


def _rate_limit():
    """简易限速：滑动窗口内不超过 RATE_LIMIT_PER_MIN 次调用。"""
    now = time.time()
    _call_times.append(now)
    # 清理 60 秒前的记录
    while _call_times and _call_times[0] < now - 60:
        _call_times.pop(0)
    if len(_call_times) >= RATE_LIMIT_PER_MIN:
        sleep_sec = 60 - (now - _call_times[0]) + 0.5
        if sleep_sec > 0:
            print(f"  限速等待 {sleep_sec:.1f}s ...")
            time.sleep(sleep_sec)


# ---------------------------------------------------------------------------
# 拉取函数
# ---------------------------------------------------------------------------
def init_api() -> ts.pro_api:
    ts.set_token(TOKEN)
    return ts.pro_api()


def get_trade_dates(pro, start: str, end: str) -> list[str]:
    """获取交易日历。"""
    df = pro.trade_cal(exchange="SSE", start_date=start, end_date=end)
    dates = df[df["is_open"] == 1]["cal_date"].tolist()
    dates.sort()
    return dates


# --- 按交易日拉取的接口 ---

DAILY_APIS = {
    "daily": {
        "fields": "ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
    },
    "adj_factor": {
        "fields": "ts_code,trade_date,adj_factor",
    },
    "daily_basic": {
        "fields": "ts_code,trade_date,turnover_rate,turnover_rate_f,volume_ratio,"
                  "pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,"
                  "total_share,float_share,total_mv,circ_mv",
    },
    "stk_limit": {
        "fields": "ts_code,trade_date,up_limit,down_limit",
    },
    "suspend_d": {
        "fields": "ts_code,trade_date,suspend_timing,suspend_type",
    },
}
# PLACEHOLDER_MORE_APIS


def fetch_daily_api(pro, api_name: str, trade_date: str, fields: str) -> pd.DataFrame:
    """拉取单个按交易日分片的接口。"""
    _rate_limit()
    func = getattr(pro, api_name)
    try:
        df = func(trade_date=trade_date, fields=fields)
    except Exception as e:
        print(f"  [WARN] {api_name} {trade_date} 失败: {e}")
        time.sleep(5)
        try:
            df = func(trade_date=trade_date, fields=fields)
        except Exception as e2:
            print(f"  [ERROR] {api_name} {trade_date} 重试失败: {e2}")
            return pd.DataFrame()
    return df


def fetch_and_save_daily(pro, api_name: str, fields: str,
                         trade_dates: list[str], out_dir: Path):
    """逐日拉取并保存。已存在的文件跳过。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(trade_dates)
    skipped = 0

    for i, td in enumerate(trade_dates):
        fpath = out_dir / f"{td}.parquet"
        if fpath.exists():
            skipped += 1
            continue

        df = fetch_daily_api(pro, api_name, td, fields)
        if len(df) > 0:
            df.to_parquet(fpath, index=False)

        if (i + 1) % 100 == 0 or i == total - 1:
            print(f"  {api_name}: {i+1}/{total} (跳过 {skipped})")


# --- 一次性拉取的接口 ---

def fetch_stock_basic(pro, out_dir: Path):
    """股票基本信息（含退市）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for status in ["L", "D", "P"]:  # 上市、退市、暂停上市
        _rate_limit()
        df = pro.stock_basic(list_status=status,
                             fields="ts_code,symbol,name,area,industry,market,"
                                    "list_date,delist_date,is_hs")
        frames.append(df)
    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_parquet(out_dir / "stock_basic.parquet", index=False)
    print(f"  stock_basic: {len(df_all)} 条")


def fetch_namechange(pro, out_dir: Path):
    """股票更名历史（用于识别 ST）。按股票分批拉取，避免单次 10000 条上限。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    fpath = out_dir / "namechange.parquet"
    if fpath.exists():
        print(f"  namechange: 已存在，跳过")
        return
    _fetch_namechange_batched(pro, out_dir)


def _fetch_namechange_batched(pro, out_dir: Path):
    """按股票代码分批拉取更名历史。"""
    basic = pd.read_parquet(out_dir / "stock_basic.parquet")
    codes = basic["ts_code"].unique().tolist()
    frames = []
    for i, code in enumerate(codes):
        _rate_limit()
        try:
            df = pro.namechange(ts_code=code)
            if len(df) > 0:
                frames.append(df)
        except Exception:
            pass
        if (i + 1) % 500 == 0:
            print(f"    namechange batch: {i+1}/{len(codes)}")
    if frames:
        df_all = pd.concat(frames, ignore_index=True)
        df_all.to_parquet(out_dir / "namechange.parquet", index=False)
        print(f"  namechange: {len(df_all)} 条")


def fetch_index_weight(pro, out_dir: Path, start: str, end: str):
    """CSI 500 / CSI 1000 成分股权重，按月拉取。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = {
        "000905.SH": "csi500",
        "000852.SH": "csi1000",
    }
    for idx_code, label in indices.items():
        frames = []
        # 按月拉取
        months = pd.date_range(start, end, freq="MS").strftime("%Y%m%d").tolist()
        for m in months:
            m_end = (pd.Timestamp(m) + pd.offsets.MonthEnd(1)).strftime("%Y%m%d")
            _rate_limit()
            try:
                df = pro.index_weight(index_code=idx_code,
                                      start_date=m, end_date=m_end)
                if len(df) > 0:
                    frames.append(df)
            except Exception as e:
                print(f"  [WARN] index_weight {label} {m}: {e}")
        if frames:
            df_all = pd.concat(frames, ignore_index=True).drop_duplicates()
            df_all.to_parquet(out_dir / f"index_weight_{label}.parquet", index=False)
            print(f"  index_weight {label}: {len(df_all)} 条")


def fetch_sw_industry(pro, out_dir: Path):
    """申万行业分类成分。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    _rate_limit()
    # 先拉申万一级行业列表
    # PLACEHOLDER_SW_FETCH
    idx = pro.index_classify(level="L1", src="SW2021")
    if len(idx) == 0:
        idx = pro.index_classify(level="L1", src="SW")
    idx.to_parquet(out_dir / "sw_index_list.parquet", index=False)
    print(f"  申万一级行业: {len(idx)} 个")

    # 拉每个行业的成分股
    frames = []
    for _, row in idx.iterrows():
        _rate_limit()
        try:
            df = pro.index_member_all(index_code=row["index_code"])
            if len(df) > 0:
                frames.append(df)
        except Exception as e:
            # 部分接口名不同，尝试 index_member
            try:
                _rate_limit()
                df = pro.index_member(index_code=row["index_code"])
                if len(df) > 0:
                    frames.append(df)
            except Exception:
                print(f"  [WARN] 行业成分 {row['index_code']}: {e}")
    if frames:
        df_all = pd.concat(frames, ignore_index=True)
        df_all.to_parquet(out_dir / "sw_industry_members.parquet", index=False)
        print(f"  行业成分: {len(df_all)} 条")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Tushare 数据拉取")
    parser.add_argument("--start", default="20100104", help="起始日期 YYYYMMDD")
    parser.add_argument("--end", default=datetime.now().strftime("%Y%m%d"),
                        help="结束日期 YYYYMMDD")
    parser.add_argument("--skip-daily", action="store_true",
                        help="跳过逐日接口（daily/adj_factor/daily_basic/stk_limit/suspend_d）")
    parser.add_argument("--only", default="", help="只拉指定接口，逗号分隔")
    args = parser.parse_args()

    pro = init_api()

    # 1. 交易日历
    print("=== 拉取交易日历 ===")
    trade_dates = get_trade_dates(pro, args.start, args.end)
    print(f"  共 {len(trade_dates)} 个交易日: {trade_dates[0]} ~ {trade_dates[-1]}")

    only_set = set(args.only.split(",")) if args.only else set()

    # 2. 逐日接口
    if not args.skip_daily:
        for api_name, cfg in DAILY_APIS.items():
            if only_set and api_name not in only_set:
                continue
            print(f"\n=== {api_name} ===")
            fetch_and_save_daily(
                pro, api_name, cfg["fields"],
                trade_dates, RAW_DIR / api_name,
            )

    # 3. 一次性接口
    if not only_set or "stock_basic" in only_set:
        print("\n=== stock_basic ===")
        fetch_stock_basic(pro, RAW_DIR)

    if not only_set or "namechange" in only_set:
        print("\n=== namechange ===")
        fetch_namechange(pro, RAW_DIR)

    if not only_set or "index_weight" in only_set:
        print("\n=== index_weight ===")
        fetch_index_weight(pro, RAW_DIR, args.start, args.end)

    if not only_set or "sw_industry" in only_set:
        print("\n=== 申万行业 ===")
        fetch_sw_industry(pro, RAW_DIR)

    print("\n=== 完成 ===")
    print(f"数据目录: {RAW_DIR}")


if __name__ == "__main__":
    main()
