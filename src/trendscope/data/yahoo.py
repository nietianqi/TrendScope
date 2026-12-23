"""Yahoo Finance 数据源（研究用途，非官方接口，数据可能有误或中断）。

Yahoo 没有 TOPIX 指数历史，用 TOPIX ETF 1306.T 代理。
政策利率、海外投资者买卖、增长预期等 Yahoo 不提供，需在 data/manual/ 中手工维护。
"""
from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd

from .market import FIELDS, MarketData, Panel
from .quality import clean_stocks, fill_index, repair_scale, trading_calendar

TOPIX_PROXY = "1306.T"
CHUNK = 200          # 全市场股票池分批下载，避免单次请求过大
OVERSEAS_TICKERS = {"^GSPC": "sp500", "^IXIC": "nasdaq", "^SOX": "sox", "^VIX": "vix", "^TNX": "us10y",
                    "JPY=X": "usdjpy", "CL=F": "oil", "HG=F": "copper", "GC=F": "gold"}
DOMESTIC_TICKERS = {"^N225": "nikkei225", "^NKVI.OS": "nikkei_vi"}


def drop_partial(df: pd.DataFrame, tz: str, close: time, now: datetime | None = None) -> pd.DataFrame:
    """去掉尚未收盘的当日 K 线，避免把盘中价当成收盘价。"""
    local = (now or datetime.now(ZoneInfo("UTC"))).astimezone(ZoneInfo(tz))
    today = pd.Timestamp(local.date())
    return df[df.index < today] if local.time() < close else df[df.index <= today]


def _download(tickers: list[str], years: float) -> pd.DataFrame:
    """分批下载；没有取到的代码整体重试一次（大批量时常有偶发失败）。"""
    import yfinance as yf
    start = pd.Timestamp.today().normalize() - pd.DateOffset(days=int(365.25 * years))

    def batch(names: list[str]) -> list[pd.DataFrame]:
        out = []
        for i in range(0, len(names), CHUNK):
            df = yf.download(names[i:i + CHUNK], start=start, auto_adjust=True, progress=False, threads=8,
                             timeout=20, group_by="column")
            if df is not None and not df.empty:
                out.append(df.loc[:, df.columns.get_level_values(1).isin(_with_data(df))])
        return out

    parts = batch(tickers)
    got = set().union(*(_with_data(p) for p in parts)) if parts else set()
    lost = [t for t in tickers if t not in got]
    if lost and got:
        parts += batch(lost)
    if not parts:
        raise RuntimeError("Yahoo 未返回数据，请检查网络或稍后重试")
    df = pd.concat(parts, axis=1)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    return df.sort_index()


def _splits(symbol: str) -> pd.Series:
    import yfinance as yf
    s = yf.Ticker(f"{symbol}.T").splits
    return s.set_axis(pd.DatetimeIndex(s.index).tz_localize(None).normalize()) if len(s) else s


def _with_data(df: pd.DataFrame) -> set[str]:
    c = df["Close"]
    return set(c.columns[c.notna().any()])


def fetch(universe: pd.DataFrame, years: float = 5) -> tuple[MarketData, list[str]]:
    """返回 (数据, 没有取到行情的代码)。"""
    symbols = list(universe.index)
    jp = drop_partial(_download([TOPIX_PROXY, *DOMESTIC_TICKERS, *(f"{s}.T" for s in symbols)], years),
                      "Asia/Tokyo", time(15, 45))
    us = drop_partial(_download(list(OVERSEAS_TICKERS), years), "America/New_York", time(17, 15))

    if TOPIX_PROXY not in jp["Close"] or jp["Close"][TOPIX_PROXY].notna().sum() == 0:
        raise RuntimeError(f"没有取到基准 {TOPIX_PROXY}，请稍后重试")
    ok = [s for s in symbols if jp["Close"].get(f"{s}.T", pd.Series(dtype=float)).notna().any()]
    if not ok:
        raise RuntimeError("股票池中没有任何股票取到行情")
    stocks = {f: jp[f.capitalize()][[f"{s}.T" for s in ok]].set_axis(ok, axis=1) for f in FIELDS}
    cal = trading_calendar(stocks["close"])
    topix = pd.DataFrame({f: jp[f.capitalize()][TOPIX_PROXY] for f in FIELDS}).dropna(subset=["close"])
    topix, fixed = repair_scale(topix, "TOPIX(1306)")
    topix, gaps = fill_index(topix, cal, "TOPIX(1306)")
    stocks, notes = clean_stocks({f: stocks[f].reindex(topix.index) for f in FIELDS}, _splits)
    panel = Panel(*(stocks[f] for f in FIELDS))
    issues = fixed + gaps + notes
    data = MarketData(
        stocks=panel, topix=topix, universe=universe.loc[ok],
        overseas=us["Close"].rename(columns=OVERSEAS_TICKERS).rename_axis(columns=None),
        domestic=jp["Close"].reindex(columns=list(DOMESTIC_TICKERS)).rename(columns=DOMESTIC_TICKERS).rename_axis(columns=None),
        issues=pd.DataFrame(issues, columns=["date", "issue"]).sort_values("date"),
    )
    return data, [s for s in symbols if s not in ok]
