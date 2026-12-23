"""市场数据容器与时间对齐。

时间约定（整个系统防未来函数的基础）：
- 选股在 JP 交易日 t 收盘后做出，信号有效性从下一交易日开盘价开始衡量。
- 海外日线按来源市场日期存储，东京收盘报告只能看日期严格早于 t 的海外收盘价。
- 宏观、资金流、财务数据一律以「发布日」为索引，而不是统计期。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from importlib.resources import files
from pathlib import Path

import pandas as pd

from .financials import load_estimates, load_statements

FIELDS = ("open", "high", "low", "close", "volume")
OVERSEAS = ("sp500", "nasdaq", "sox", "vix", "us10y", "usdjpy", "oil", "copper", "gold")
DOMESTIC = ("nikkei225", "nikkei_vi")
STALE_LIMIT = 5


@dataclass(frozen=True)
class Panel:
    """原始 OHLCV。停牌日保持 NaN。"""
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    @cached_property
    def filled(self) -> "Panel":
        """指标计算用：短暂停牌沿用前收，成交量记 0。"""
        c = self.close.ffill(limit=STALE_LIMIT)
        return Panel(self.open.fillna(c), self.high.fillna(c), self.low.fillna(c), c,
                     self.volume.fillna(0).where(c.notna()))

    @cached_property
    def turnover(self) -> pd.DataFrame:
        return self.filled.close * self.filled.volume

    def map(self, fn) -> "Panel":
        return Panel(*(fn(getattr(self, f)) for f in FIELDS))


@dataclass(frozen=True)
class MarketData:
    stocks: Panel
    topix: pd.DataFrame                      # OHLCV；索引即 JP 交易日历
    universe: pd.DataFrame                   # index=symbol, 列 name/sector/themes
    overseas: pd.DataFrame = field(default_factory=pd.DataFrame)
    domestic: pd.DataFrame = field(default_factory=pd.DataFrame)
    macro: pd.DataFrame = field(default_factory=pd.DataFrame)
    flows: pd.DataFrame = field(default_factory=pd.DataFrame)
    statements: pd.DataFrame = field(default_factory=pd.DataFrame)   # 见 data/financials.py
    estimates: pd.DataFrame = field(default_factory=pd.DataFrame)
    issues: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["date", "issue"]))
    synthetic: bool = False

    def __post_init__(self):
        cal = self.calendar
        if not cal.is_monotonic_increasing or cal.has_duplicates:
            raise ValueError("TOPIX 日期必须严格递增且无重复")
        if not self.stocks.close.index.equals(cal):
            raise ValueError("个股面板必须与 TOPIX 交易日历对齐")
        missing = set(self.stocks.close.columns) - set(self.universe.index)
        if missing:
            raise ValueError(f"股票池缺少行业信息: {sorted(missing)[:5]}")

    @property
    def calendar(self) -> pd.DatetimeIndex:
        return self.topix.index

    @property
    def symbols(self) -> list[str]:
        return list(self.stocks.close.columns)

    @property
    def sectors(self) -> pd.Series:
        return self.universe["sector"].reindex(self.symbols)

    def themes(self, symbol: str) -> tuple[str, ...]:
        raw = self.universe.at[symbol, "themes"]
        return tuple(t for t in str(raw).split(";") if t) if pd.notna(raw) else ()

    @cached_property
    def overseas_available(self) -> pd.DataFrame:
        # 移动自然日标签，保留美国交易日以及日本休市期间的更新。
        return self.overseas.shift(freq="D") if len(self.overseas) else self.overseas

    def aligned(self, table: str, column: str, limit: int | None = STALE_LIMIT) -> pd.Series:
        """取一列并按「≤ t 的最近值」对齐到 JP 日历；没有该数据则返回全 NaN。"""
        df: pd.DataFrame = self.overseas_available if table == "overseas" else getattr(self, table)
        if column not in df.columns:
            return pd.Series(float("nan"), index=self.calendar, name=column)
        return asof(df[column], self.calendar, limit)

    def truncate(self, end) -> "MarketData":
        """只保留 end 及以前的数据（测试无未来函数、复现历史日报用）。"""
        end = pd.Timestamp(end)
        cut = lambda d: d.loc[:end] if len(d) else d
        s, e = self.statements, self.estimates
        return MarketData(self.stocks.map(cut), cut(self.topix), self.universe, cut(self.overseas),
                          cut(self.domestic), cut(self.macro), cut(self.flows),
                          s[s["period_end"] <= end] if len(s) else s, e[e["date"] <= end] if len(e) else e,
                          self.issues[self.issues["date"] <= end] if len(self.issues) else self.issues, self.synthetic)


def asof(s: pd.Series, calendar: pd.DatetimeIndex, limit_days: int | None) -> pd.Series:
    """limit_days 约为交易日数：超过则视为过期，返回 NaN 而不是无限沿用旧值。"""
    s = s.dropna()
    if s.empty:
        return pd.Series(float("nan"), index=calendar, name=s.name)
    tol = None if limit_days is None else pd.Timedelta(days=int(limit_days * 7 / 5) + 3)
    return s.reindex(calendar, method="ffill", tolerance=tol)


def load_universe(path: str | Path | None = None) -> pd.DataFrame:
    src = path or files("trendscope").joinpath("data/universe.csv")
    with open(src, encoding="utf-8-sig") as f:
        df = pd.read_csv(f, dtype=str).set_index("symbol")
    if df.index.has_duplicates:
        raise ValueError("股票池代码重复")
    return df


# ---------- 目录持久化：每张表一个 CSV，方便用任何数据源替换 ----------

_TABLES = ("overseas", "domestic", "macro", "flows")


def save_dir(data: MarketData, path: str | Path) -> None:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    for f in FIELDS:
        getattr(data.stocks, f).to_csv(root / f"stock_{f}.csv", index_label="date")
    data.topix.to_csv(root / "topix.csv", index_label="date")
    data.universe.to_csv(root / "universe.csv", index_label="symbol", encoding="utf-8")
    for t in _TABLES:
        if len(getattr(data, t)):
            getattr(data, t).to_csv(root / f"{t}.csv", index_label="date")
    data.issues.to_csv(root / "issues.csv", index=False, encoding="utf-8")
    marker = root / "SYNTHETIC"
    marker.touch() if data.synthetic else marker.unlink(missing_ok=True)


def load_dir(path: str | Path, manual: str | Path | None = None,
             financials: str | Path | None = None) -> MarketData:
    """读取行情目录；manual 目录中的同名表（宏观/资金流）优先。"""
    root = Path(path)
    if not (root / "topix.csv").exists():
        raise FileNotFoundError(f"{root} 中没有行情数据，请先运行 trendscope fetch 或使用 --demo")

    def table(name: str) -> pd.DataFrame:
        for base in (Path(manual) if manual else None, root):
            if base and (base / f"{name}.csv").exists():
                df = pd.read_csv(base / f"{name}.csv", index_col="date", parse_dates=True)
                if len(df):
                    return df.sort_index()
        return pd.DataFrame()

    def context(name: str) -> pd.DataFrame:
        # 手动维护的列整列优先，避免混合两个来源的同一周数据。
        source = table(name)
        feed = table(name + "_feed")
        if not feed.empty:
            feed = feed.drop(columns=source.dropna(axis=1, how="all").columns, errors="ignore")
            source = pd.concat([source.dropna(axis=1, how="all"), feed], axis=1).sort_index()
        if source.index.has_duplicates:
            raise ValueError(f"{name} 同一日期有多条记录")
        return source

    flows = context("flows")
    margin = context("margin")
    if not margin.empty:
        flows = pd.concat([flows, margin], axis=1).sort_index()
    log = root / "issues.csv"
    issues = pd.read_csv(log, parse_dates=["date"]) if log.exists() else pd.DataFrame(columns=["date", "issue"])
    topix = table_wide(root / "topix.csv")
    # 只补下载时明确标记为沿用前收的占位行，保留原始文件和后续补回的有效行情。
    gaps = table("topix_gaps")
    if not gaps.empty and not (root / "SYNTHETIC").exists():
        mask = issues["issue"].eq("TOPIX(1306) 缺当日行情，沿用前收")
        missing = topix.index[topix.volume.eq(0)].intersection(issues.loc[mask, "date"])
        for day in missing.intersection(gaps.index):
            bar = gaps.loc[day, list(FIELDS)]
            if gaps.index.has_duplicates or not (0 < bar.low <= min(bar.open, bar.close)
                    <= max(bar.open, bar.close) <= bar.high and bar.volume > 0):
                raise ValueError("topix_gaps 日期重复或行情无效")
            topix.loc[day, list(FIELDS)] = bar.astype(float)
            issues.loc[mask & issues.date.eq(day), "issue"] = "TOPIX(1306) 已按 topix_gaps 补齐"
    return MarketData(
        stocks=Panel(*(table_wide(root / f"stock_{f}.csv") for f in FIELDS)),
        topix=topix,
        universe=load_universe(root / "universe.csv"),
        overseas=table("overseas"), domestic=table("domestic"), macro=context("macro"),
        flows=flows, statements=load_statements(financials) if financials else pd.DataFrame(),
        estimates=load_estimates(financials) if financials else pd.DataFrame(), issues=issues,
        synthetic=(root / "SYNTHETIC").exists(),
    )


def table_wide(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, index_col="date", parse_dates=True).astype(float)
