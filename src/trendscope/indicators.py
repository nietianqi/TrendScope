"""纯函数指标。输入输出都是 日期×标的 的宽表，只使用当日及以前的数据。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ma(x, n: int):
    return x.rolling(n, min_periods=n).mean()


def ret(x, n: int):
    return x.pct_change(n, fill_method=None)


def realized_vol(x, n: int = 20):
    return ret(x, 1).rolling(n, min_periods=n).std() * np.sqrt(252)


def flag(cond, *inputs):
    """布尔条件 → 1/0；任一输入缺失 → NaN。未知绝不能悄悄变成「否」或「是」。"""
    out = cond.astype(float)
    for x in inputs:
        out = out.where(x.notna())
    return out


def atr(high, low, close, n: int = 20):
    prev = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev).abs(), (low - prev).abs()))
    return tr.rolling(n, min_periods=n).mean()


def rolling_drawdown(close, n: int):
    """窗口内最大回撤（正数）。"""
    if n < 1:
        raise ValueError("回撤窗口必须为正")
    values = close.to_numpy(dtype=float)
    out = np.full_like(values, np.nan)
    # 按块计算每个独立窗口内的峰值，避免构造全市场三维临时数组。
    if len(values) >= n:
        windows = np.lib.stride_tricks.sliding_window_view(values, n, axis=0)
        for start in range(0, len(windows), 16):
            block = windows[start:start + 16]
            peak = np.maximum.accumulate(block, axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                np.divide(block, peak, out=peak)
            out[start + n - 1:start + n - 1 + len(block)] = 1 - peak.min(axis=-1)
    result = close.astype(float).copy()
    result.iloc[:] = out
    return result


def relative_strength(close: pd.DataFrame, bench: pd.Series, n: int) -> pd.DataFrame:
    """个股区间涨幅 − 基准区间涨幅。"""
    return ret(close, n).sub(ret(bench, n), axis=0)


def pivots(x: pd.DataFrame, k: int, kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """最近两个已确认的分形高/低点 (last, previous)。

    中心点在 k 根之后才算确认，所以 t 日的结果只依赖 t 日及以前。
    """
    s = x if kind == "high" else -x
    center = s.shift(k)
    left = s.rolling(k).max().shift(k + 1)
    right = s.rolling(k).max()
    hit = (center > left) & (center >= right)
    events = center.where(hit)
    last = events.ffill()
    prev = last.shift(1).where(hit).ffill()
    return (last, prev) if kind == "high" else (-last, -prev)


def vwap(bars: pd.DataFrame) -> pd.Series:
    """单个交易日的分钟线 VWAP（列 high/low/close/volume）。"""
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3
    return (typical * bars["volume"]).cumsum() / bars["volume"].cumsum().replace(0, np.nan)
