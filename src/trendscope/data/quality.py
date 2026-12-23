"""行情清洗：只修复有把握的错误，且每次修补都留下记录，在报告中可见。"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICES = ["open", "high", "low", "close"]
FACTORS = (2, 3, 4, 5, 10, 20, 100)
MAX_GLITCH = 5          # 比例错误最多持续的行数
TOL = 0.12


def repair_scale(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, list[tuple[pd.Timestamp, str]]]:
    """修复短暂的拆分复权错误：价格突然变为 1/k（或 k 倍），几天内又按同一倍数跳回。

    只处理「跳出又跳回」的情形；单向跳变可能是真实行情，不动。
    """
    df, issues = df.copy(), []
    c = df["close"].to_numpy(dtype=float).copy()
    i = 1
    while i < len(c):
        ratio = c[i] / c[i - 1]
        k = next((f for f in (*FACTORS, *(1 / f for f in FACTORS)) if abs(ratio / f - 1) < TOL), None)
        if k is not None:
            for j in range(i + 1, min(i + 1 + MAX_GLITCH, len(c))):
                if abs(c[j] / c[j - 1] * k - 1) < TOL:
                    rows = df.index[i:j]
                    df.loc[rows, PRICES] /= k
                    df.loc[rows, "volume"] *= k
                    c[i:j] /= k
                    issues += [(d, f"{name} 价格比例错误（×{k:g}），已修复") for d in rows]
                    i = j
                    break
        i += 1
    return df, issues


def trading_calendar(close: pd.DataFrame, min_share: float = 0.5) -> pd.DatetimeIndex:
    """多数股票有成交的日期 = 交易日。不依赖任何单一标的，避免它缺数据时整天丢失。"""
    return close.index[close.notna().mean(axis=1) >= min_share]


def fill_index(df: pd.DataFrame, cal: pd.DatetimeIndex, name: str) -> tuple[pd.DataFrame, list]:
    """基准缺失的交易日沿用前收（该日涨跌记为 0，次日涨跌包含两天）。"""
    out = df.reindex(cal)
    gaps = out.index[out["close"].isna()]
    prev = out["close"].ffill()
    for c in PRICES:
        out[c] = out[c].fillna(prev)
    out["volume"] = out["volume"].fillna(0)
    first = out["close"].first_valid_index()
    return out.loc[first:], [(d, f"{name} 缺当日行情，沿用前收") for d in gaps if d > first]


def extreme_moves(close: pd.DataFrame, limit: float = 0.5) -> list[tuple[pd.Timestamp, str]]:
    """东证有涨跌停制度，单日超过 ±50% 极可能是数据错误：只标记，不修改。"""
    r = close.pct_change(fill_method=None)
    rows, cols = np.nonzero((r.abs() > limit).to_numpy())
    return [(r.index[i], f"{r.columns[j]} 单日 {r.iat[i, j]:+.0%}，请核对") for i, j in zip(rows, cols)]


def adjust_split(df: pd.DataFrame, splits: pd.Series, name: str) -> tuple[pd.DataFrame, list]:
    """数据源漏做的拆分复权：官方有 1:k 拆分记录，且记录日前后价格仍跳变为 1/k → 之前的价格统一除以 k。

    已正确复权的序列不会出现这种跳变，因此不会被重复调整。
    """
    df, issues = df.copy(), []
    r = df["close"].dropna()
    r = (r / r.shift(1)).dropna()
    for day, k in splits.items():
        if not np.isfinite(k) or k <= 0 or abs(k - 1) < 0.2:
            continue
        near = r[(r.index >= day - pd.Timedelta(days=5)) & (r.index <= day + pd.Timedelta(days=5))]
        hit = near[(near * k - 1).abs() < TOL]
        if len(hit):
            before = df.index < hit.index[0]
            df.loc[before, PRICES] /= k
            df.loc[before, "volume"] *= k
            issues.append((hit.index[0], f"{name} 漏做 1:{k:g} 拆分复权，已修复"))
    return df, issues


def clean_stocks(stocks: dict[str, pd.DataFrame], get_splits) -> tuple[dict[str, pd.DataFrame], list]:
    """只处理出现异常跳变的股票。get_splits(symbol) 返回 日期→拆分比例。"""
    stocks = {k: v.copy() for k, v in stocks.items()}
    close = stocks["close"]
    r = close.pct_change(fill_method=None)
    issues = []
    for s in r.columns[(r.abs() > 0.45).any()]:
        df = pd.DataFrame({k: v[s] for k, v in stocks.items()})
        ghost = df.index[(r[s].abs() > 0.45) & ~(df["volume"] > 0)]
        df.loc[ghost] = np.nan
        issues += [(d, f"{s} 零成交的异常价格，已剔除") for d in ghost]
        traded = df.dropna(subset=["close"])
        traded, a = repair_scale(traded, s)
        traded, b = adjust_split(traded, get_splits(s), s)
        issues += a + b
        for k in stocks:
            stocks[k][s] = traded[k].reindex(stocks[k].index)
    return stocks, issues + extreme_moves(stocks["close"])
