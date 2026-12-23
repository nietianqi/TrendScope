"""日线启动初期预警。信号计算不读取后续数据，也不更改原策略交易许可。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import Analysis
from .indicators import ret
from .validation import Validator

WATCH = "临近突破"
BREAK = "初次放量突破"


def confirmed(a: Analysis) -> pd.DataFrame:
    """原策略重点股，包括未进入前十的股票。"""
    return (a.screen.eligible & a.screen.trigger).mul(a.market_block.eq(""), axis=0)


def signals(a: Analysis, date=None, *, history=False, sessions=1) -> pd.DataFrame:
    """返回 0 无预警、1 临近突破、2 已突破。单日只计算必要的回看区间。"""
    cfg, p = a.config.early, a.data.stocks
    d = a.resolve(date)
    stop = a.data.calendar.get_loc(d) + 1
    if sessions < 1:
        raise ValueError("回看交易日数必须为正")
    span = slice(0 if history else max(0, stop - sessions - 60 - cfg.cooldown), stop)
    c, h = p.close.iloc[span], p.high.iloc[span]
    ma20, ma60 = a.trend.ma20.iloc[span], a.trend.ma60.iloc[span]
    bench = a.data.topix.iloc[span]
    r1, r5 = ret(c, 1), ret(c, 5)
    excess = r5.sub(ret(bench.close.where(bench.volume > 0), 5), axis=0)
    change = c / ma20 - 1
    low = c.rolling(20).min()
    high = h.shift(1).rolling(10).max()
    gap = c / high - 1
    fresh = (p.volume.iloc[span] > 0).rolling(21).min().eq(1)
    base = (a.screen.layers["liquid"].iloc[span] & fresh
            & (r1 > 0) & (r1 <= cfg.max_day) & (r5 > 0) & (r5 <= cfg.max_5d)
            & (ret(c, 20) <= cfg.max_20d) & (ret(c, 60) <= cfg.max_60d)
            & (c / low - 1 <= cfg.max_from_low)
            & (change > 0) & (change <= cfg.max_above_ma20)
            & (c >= ma60 * (1 - cfg.max_below_ma60)) & (excess > 0))
    cross = ((change > 0) & (change.shift() <= 0)).rolling(3).max().eq(1)
    turn = (excess.shift(3) <= 0) & (ma20 >= ma20.shift(3))
    watch = base & (gap >= -cfg.near_high) & (gap <= 0) & (cross | turn)
    breakout = base & (gap > 0) & (a.trend.volume_ratio.iloc[span] >= cfg.min_volume_ratio)
    # 避免把近期已出现的重点股或连续触发的信号重复列为首次启动。
    prior = (watch | breakout).shift(1, fill_value=False).rolling(cfg.cooldown).max()
    recent = confirmed(a).iloc[span].rolling(cfg.cooldown + 1).max()
    events = (watch.astype("int8") + 2 * breakout.astype("int8")).where(
        prior.eq(0) & recent.eq(0), 0)
    return events if history else events.tail(sessions)


def candidates(a: Analysis, date=None) -> pd.DataFrame:
    d = a.resolve(date)
    row = signals(a, d).iloc[0]
    names = row.index[row > 0]
    c = a.data.stocks.close.loc[:d, names].tail(61)
    high = a.data.stocks.high.loc[:d, names].iloc[-11:-1].max()
    close = c.iloc[-1]
    result = pd.DataFrame({
        "日期": d, "名称": a.data.universe.loc[names, "name"], "行业": a.data.sectors[names],
        "预警": row.loc[names].map({1: WATCH, 2: BREAK}), "收盘": close,
        **{f"{n}日涨幅": close / c.iloc[-1-n] - 1 for n in (1, 5, 20, 60) if len(c) > n},
        "前10日高点": high, "量比": a.trend.volume_ratio.loc[d, names],
        "MA20": a.trend.ma20.loc[d, names], "距20日低收": close / c.tail(20).min() - 1,
        "基本面": a.fundamentals.state.loc[d, names], "EPS修正": a.fundamentals.revision.loc[d, names],
        "行业过筛": a.screen.layers["sector_ok"].loc[d, names],
        "状态": a.market_block.at[d] or "仅预警，未确认开仓",
    }, index=names)
    return result.rename_axis("代码").sort_values("量比", ascending=False, kind="stable")


def evaluate(a: Analysis, end=None, start=None, horizon=20) -> pd.DataFrame:
    """以未来是否进入原重点池、持有期收益两个独立标准评估首次预警。"""
    v = Validator(a, horizon, start=start, end=end)
    event = signals(a, end, history=True).loc[v.idx].to_numpy()
    target = confirmed(a).to_numpy()
    pos = a.data.calendar.get_indexer(v.idx)
    fwd = v.fwd.to_numpy()
    rows = []
    for code, label in [(1, WATCH), (2, BREAK), (0, "全部预警")]:
        i, j = np.nonzero(event == code if code else event > 0)
        if not len(i):
            continue
        lag = np.zeros(len(i), dtype=int)
        for day in range(1, horizon + 1):
            lag[(lag == 0) & target[pos[i] + day, j]] = day
        returns = fwd[i, j]
        valid = np.isfinite(returns)
        excess = returns - v.base.to_numpy()[i]
        avg = pd.Series(excess).groupby(i).mean().mean()
        rows.append({"类型": label, "预警次数": len(i), "转为重点": int((lag > 0).sum()),
                     "转为重点比例": (lag > 0).mean(),
                     "转为重点的中位天数": np.median(lag[lag > 0]) if lag.any() else np.nan,
                     "可计算收益次数": valid.sum(),
                     "期末亏损比例": (returns[valid] < 0).mean() if valid.any() else np.nan,
                     "日均分组超额": avg})
    return pd.DataFrame(rows)
