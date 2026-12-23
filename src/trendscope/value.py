"""在早期预警池中按筛选日的盈利预期比较估值。仅供观察，不授予交易许可。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import Analysis
from .early import BREAK, WATCH, confirmed, signals
from .fundamentals import IMPROVING, NEUTRAL, REVISION_RANGE

PERIODS = ["0y", "+1y"]
MIN_PEERS = 5
DISCOUNT = 0.20


def snapshot(data, d):
    """两个财年必须来自同一日。防止跨财年混用或将最新盈利预测回填到历史。"""
    close = data.stocks.close.loc[d].where(data.stocks.volume.loc[d] > 0)
    e = data.estimates
    blank = pd.DataFrame(index=close.index, columns=PERIODS, dtype=float)
    if e.empty:
        return blank, blank.copy()
    e = e.loc[e.date.eq(d) & e.period.isin(PERIODS)]
    def wide(field):
        return e.pivot(index="symbol", columns="period", values=field).reindex_like(blank)
    eps, past = wide("current"), wide("d90")
    pe = eps.where(eps > 0).rdiv(close.where(close > 0), axis=0)
    pe = pe.where(np.isfinite(pe) & (pe > 0)).dropna().reindex_like(blank)
    ratio = eps / past.where(past > 0)
    lo, hi = REVISION_RANGE
    return pe, ratio.where((ratio >= lo) & (ratio <= hi)) - 1


def screen(a: Analysis, date=None, sessions=10, guidance=None):
    """输出近期发出预警的所有股票及未通过原因。估值只在复核日计算。"""
    d, data, cfg = a.resolve(date), a.data, a.config.early
    events = signals(a, d, sessions=sessions)
    pe, revisions = snapshot(data, d)
    c = data.stocks.close.loc[:d].tail(61)
    ma = a.trend.ma20.loc[events.index]
    promoted = confirmed(a).loc[events.index]
    # 指引仅用于敏感性检查，不混入同行一致预期中位数。
    company = {}
    if guidance is not None and guidance.exists() and not data.synthetic:
        g = pd.read_csv(guidance, parse_dates=["date"], dtype={"symbol": str})
        today = g[g.date.eq(d)].set_index("symbol")
        if not today.index.is_unique:
            raise ValueError("同一复核日的公司指引存在重复股票代码")
        company = today.eps.to_dict()
    rows = []
    for s in events.columns[events.gt(0).any()]:
        t = events.index[events[s] > 0][-1]
        group = data.sectors[s]
        peers = pe.loc[data.sectors.eq(group)].drop(index=s).dropna()
        med = peers.median()
        discount = 1 - pe.loc[s] / med
        fund = a.fundamentals.state.at[d, s]
        rev = revisions.loc[s]
        sector_ok = bool(a.screen.layers["sector_ok"].at[d, s])
        price, ma20 = c.at[d, s], ma.at[d, s]
        eps = company.get(s, np.nan)
        company_pe = price / eps if eps > 0 else np.nan
        stress = 1 - company_pe / med["0y"] if len(peers) >= MIN_PEERS else np.nan
        high = data.stocks.high.loc[:d, s].iloc[-11:-1].max()
        vr = a.trend.volume_ratio.at[d, s]
        r5, r20, r60 = (price / c[s].iloc[-1-n] - 1 for n in (5, 20, 60))
        since = price / c.at[t, s] - 1
        issues = []
        if pe.loc[s].isna().any():
            issues.append("缺同日两年正盈利预测或有效股价")
        elif len(peers) < MIN_PEERS:
            issues.append("同行不足")
        elif discount.min() < DISCOUNT - 1e-12:
            issues.append("两年折价未均达20%")
        if rev.isna().any() or rev.min() < 0:
            issues.append("EPS下修或数据不足")
        if fund not in (IMPROVING, NEUTRAL):
            issues.append("基本面" + fund)
        value_ok = not issues
        if not (a.screen.layers["liquid"].at[d, s] and
                data.stocks.volume.loc[t:d, s].gt(0).all()):
            issues.append("成交不足")
        if not (price > ma20 and price >= high * (1 - cfg.near_high) and r5 > 0):
            issues.append("趋势未保持")
        if (price > ma20 * (1 + cfg.max_above_ma20) or since > cfg.max_above_ma20
                or r5 > cfg.max_5d or r20 > cfg.max_20d or r60 > cfg.max_60d
                or price > c[s].tail(20).min() * (1 + cfg.max_from_low)):
            issues.append("涨幅或乖离超限")
        if promoted.loc[t:d, s].any():
            issues.append("已进过原重点池")
        if not sector_ok:
            issues.append("行业未过筛")
        if a.market_block.at[d]:
            issues.append(a.market_block.at[d])
        retry = (c.loc[t:d, s] <= ma.loc[t:d, s]).any()
        stage = "放量突破" if price > high and vr >= cfg.min_volume_ratio else (
            "突破量不足" if price > high else "未突破")
        rows.append({
            "代码": s, "名称": data.universe.at[s, "name"], "行业": group,
            "复核日": d, "预警日": t, "原预警": BREAK if events.at[t, s] == 2 else WATCH,
            "估值和盈利过筛": value_ok, "观察入选": not issues,
            "复核": "、".join(issues) or "仅观察", "当前形态": stage,
            "预警后曾跌回MA20": retry, "收盘": price, "预警收盘": c.at[t, s],
            "预警后涨幅": since, "5日涨幅": r5, "20日涨幅": r20, "60日涨幅": r60,
            "MA20": ma20, "前10日高点": high, "量比": vr, "基本面": fund,
            "行业过筛": sector_ok, "同行数": len(peers),
            "公司指引EPS": eps, "公司指引PE": company_pe, "按指引替换本年EPS后折价": stress,
            **{label + key: val[p] for label, p in zip(("本年", "次年"), PERIODS)
               for key, val in (("PE", pe.loc[s]), ("同行PE", med), ("折价", discount),
                                ("EPS修正", rev))},
        })
    if not rows:
        return pd.DataFrame(columns=["代码", "估值和盈利过筛", "观察入选", "复核"]).set_index("代码")
    return pd.DataFrame(rows).set_index("代码").sort_values(
        ["观察入选", "估值和盈利过筛", "预警日"], ascending=False, kind="stable")
