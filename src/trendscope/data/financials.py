"""Yahoo 财务报表与一致预期。增量合并保存，历史随每次更新变长。

- statements.csv：每只股票每期一行（FY=年度，Q=单季），金额为日元。已保存的数值不被后来的重述覆盖，
  冻结首次快照，避免把事后补全的数据追溯到过去。
- estimates.csv：每次抓取追加一份快照。Yahoo 只提供「当前」预期，历史只能靠自己积累。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

FIELDS = {"OperatingRevenue": "revenue", "OperatingIncome": "op_income", "NetIncomeCommonStockholders": "net_income",
          "GrossProfit": "gross_profit", "OperatingCashFlow": "op_cf", "Inventory": "inventory",
          "StockholdersEquity": "equity"}
KINDS = {"annual": "FY", "quarterly": "Q"}
KEY = ["symbol", "period_end", "kind"]
URL = "https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/"
EST_COLS = ["date", "symbol", "period", "current", "d30", "d90"]
THREADS = 6


def parse_timeseries(symbol: str, payload: dict) -> list[dict]:
    rows: dict[tuple, dict] = {}
    for item in payload["timeseries"].get("result") or []:
        name = item["meta"]["type"][0]
        prefix = next((p for p in KINDS if name.startswith(p)), None)
        field = FIELDS.get(name[len(prefix):]) if prefix else None
        if field is None:
            continue
        for v in item.get(name) or []:
            if v and v.get("currencyCode", "JPY") == "JPY":       # 外币报表不能与日元混算
                k = (symbol, v["asOfDate"], KINDS[prefix])
                rows.setdefault(k, dict(zip(KEY, k)))[field] = v["reportedValue"]["raw"]
    return list(rows.values())


def _statement(symbol: str) -> list[dict]:
    from yfinance.data import YfData
    r = YfData().get(URL + f"{symbol}.T", timeout=20, params={
        "symbol": f"{symbol}.T", "type": ",".join(p + f for p in KINDS for f in FIELDS),
        "period1": 1_400_000_000, "period2": int(time.time())})
    r.raise_for_status()
    return parse_timeseries(symbol, r.json())


def _available_day() -> pd.Timestamp:
    now = pd.Timestamp.now(tz="Asia/Tokyo")
    return now.tz_localize(None).normalize() + pd.Timedelta(days=int(now.hour * 60 + now.minute >= 930))


def _estimate(symbol: str) -> list[dict]:
    import yfinance as yf
    t = yf.Ticker(f"{symbol}.T").eps_trend
    if t is None or "current" not in t:
        return []
    today = _available_day()
    return [dict(zip(EST_COLS, (today, symbol, p, t.at[p, "current"], t.at[p, "30daysAgo"], t.at[p, "90daysAgo"])))
            for p in ("0y", "+1y") if p in t.index and pd.notna(t.at[p, "current"])]


def _all(fn, symbols: list[str]) -> tuple[list[dict], list[str]]:
    """并发抓取；失败的稍后重试一次。返回 (行, 仍然失败的代码)。"""
    rows, todo = [], list(symbols)
    for attempt in range(2):
        failed = []

        def safe(s):
            try:
                return s, fn(s)
            except Exception:           # 网络/限流/单只股票异常都不应中断整批
                return s, None

        with ThreadPoolExecutor(THREADS) as ex:
            for s, r in ex.map(safe, todo):
                failed.append(s) if r is None else rows.extend(r)
        todo = failed
        if not todo:
            break
        time.sleep(5 if attempt == 0 else 0)
    return rows, todo


def merge_statements(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """旧值优先，新值只补空缺；first_seen 保留最早一次。"""
    if old.empty:
        return new.sort_values(KEY).reset_index(drop=True)
    m = old.set_index(KEY).combine_first(new.set_index(KEY))
    return m.reset_index().sort_values(KEY).reset_index(drop=True)


def update(symbols: list[str], folder: str | Path) -> dict[str, object]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows, bad = _all(_statement, symbols)
    if not rows:
        raise RuntimeError("Yahoo 未返回财务数据，可能被限流，请稍后重试")
    new = pd.DataFrame(rows).reindex(columns=[*KEY, *FIELDS.values()])
    new["period_end"] = pd.to_datetime(new["period_end"])
    new["first_seen"] = _available_day()
    old = load_statements(folder)
    # 同一期间后补字段缺乏独立可见日，严格存档只追加新期。
    if len(old):
        new_keys = pd.MultiIndex.from_frame(new[KEY])
        new_periods = new[~new_keys.isin(pd.MultiIndex.from_frame(old[KEY]))]
    else:
        new_periods = new
    merged = merge_statements(old, new_periods)
    merged.to_csv(folder / "statements.csv", index=False)

    est, bad_est = _all(_estimate, symbols)
    e = pd.concat([x for x in (load_estimates(folder), pd.DataFrame(est, columns=EST_COLS)) if len(x)] or
                  [pd.DataFrame(columns=EST_COLS)])
    e.drop_duplicates(["date", "symbol", "period"], keep="last").to_csv(folder / "estimates.csv", index=False)
    return {"报表股票数": new["symbol"].nunique(), "新增期数": len(merged) - len(old), "报表失败": bad,
            "有盈利预期的股票数": len({r["symbol"] for r in est}), "预期失败": bad_est}


def _load(path: Path, dates: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"symbol": str}, parse_dates=dates) if path.exists() else pd.DataFrame()


def load_statements(folder) -> pd.DataFrame:
    return _load(Path(folder) / "statements.csv", ["period_end", "first_seen"])


def load_estimates(folder) -> pd.DataFrame:
    return _load(Path(folder) / "estimates.csv", ["date"])
