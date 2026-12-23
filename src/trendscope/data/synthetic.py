"""合成行情：仅用于演示流程与自动化测试，收益数字没有任何投资含义。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .market import MarketData, Panel, load_universe


def make_synthetic(days: int = 900, seed: int = 7, end: str = "2026-12-18") -> MarketData:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(end=end, periods=days, name="date")
    uni = load_universe()
    sectors = uni["sector"].unique()

    # 牛 / 震荡 / 熊 交替的市场因子
    drift, vol = np.empty(days), np.empty(days)
    i, k = 0, 0
    cycle = [(0.0011, 0.008), (0.0, 0.009), (-0.0013, 0.015), (0.0009, 0.009)]
    while i < days:
        n = int(rng.integers(90, 190))
        drift[i:i + n], vol[i:i + n] = cycle[k % 4]
        i, k = i + n, k + 1
    mkt = drift + vol * rng.standard_normal(days)

    def slow(n, half, scale):  # 缓慢变化的漂移 → 行业/个股趋势
        a, out, e = np.exp(-1 / half), np.zeros((days, n)), rng.standard_normal((days, n))
        for t in range(1, days):
            out[t] = a * out[t - 1] + np.sqrt(1 - a * a) * scale * e[t]
        return out

    sec = slow(len(sectors), 60, 0.0012) + 0.005 * rng.standard_normal((days, len(sectors)))
    sid = pd.Categorical(uni["sector"], categories=sectors).codes
    n = len(uni)
    beta = rng.uniform(0.7, 1.3, n)
    r = beta * mkt[:, None] + sec[:, sid] + slow(n, 50, 0.0012) + 0.012 * rng.standard_normal((days, n))
    close = rng.uniform(800, 5000, n) * np.exp(np.cumsum(r, axis=0))
    gap = 0.004 * rng.standard_normal((days, n))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(gap)
    span = 0.006 * np.abs(rng.standard_normal((2, days, n)))
    high = np.maximum(open_, close) * (1 + span[0])
    low = np.minimum(open_, close) * (1 - span[1])
    volume = rng.uniform(1e6, 8e6, n) * np.exp(0.25 * rng.standard_normal((days, n)) + 12 * np.abs(r))
    frame = lambda a: pd.DataFrame(a, index=cal, columns=uni.index)
    panel = Panel(*(frame(a) for a in (open_, high, low, close, volume)))

    tc = 2500 * np.exp(np.cumsum(mkt))
    to = np.r_[tc[0], tc[:-1]]
    topix = pd.DataFrame({"open": to, "high": np.maximum(to, tc) * 1.003, "low": np.minimum(to, tc) * 0.997,
                          "close": tc, "volume": volume.sum(axis=1)}, index=cal)

    z = lambda s: s * rng.standard_normal(days)
    level = lambda x0, x: x0 * np.exp(np.cumsum(x))
    fear = pd.Series(vol, cal).ewm(span=15).mean().to_numpy() * np.sqrt(252) * 100
    overseas = pd.DataFrame({
        "sp500": level(5000, 0.7 * mkt + z(0.006)), "nasdaq": level(16000, 0.9 * mkt + z(0.009)),
        "sox": level(5000, 1.2 * mkt + z(0.014)), "vix": fear * np.exp(z(0.06)) + 2,
        "us10y": 4 + np.cumsum(z(0.03)), "usdjpy": level(145, z(0.005)), "oil": level(75, z(0.018)),
        "copper": level(4, z(0.012)), "gold": level(2300, z(0.009))}, index=cal)
    domestic = pd.DataFrame({"nikkei225": level(38000, 1.05 * mkt + z(0.004)),
                             "nikkei_vi": fear * np.exp(z(0.05)) + 4}, index=cal)
    m = cal[::21]
    macro = pd.DataFrame({
        "us_policy_rate": 5 - 0.25 * np.floor(np.linspace(0, 6, len(m))), "jp_policy_rate": 0.5,
        "global_growth": 100 + np.cumsum(rng.standard_normal(len(m)) * 0.3),
        "inflation": 2.5 + np.cumsum(rng.standard_normal(len(m)) * 0.1)}, index=m)
    w = cal[::5]
    flows = pd.DataFrame({"foreign_net_buy": 3e13 * pd.Series(mkt, cal).rolling(5).mean().reindex(w).to_numpy()
                          + 5e10 * rng.standard_normal(len(w))}, index=w)
    # 财报：3 月决算，单季为主，年度为四季之和；覆盖 5 年以便同比与增速比较
    qe = pd.date_range(end=cal[-1], periods=21, freq="QE")
    rows = []
    for s in uni.index:
        rev = rng.uniform(2e10, 5e11) * np.exp(np.cumsum(rng.normal(0.01, 0.04, len(qe))))
        m = np.clip(0.08 + np.cumsum(rng.normal(0, 0.006, len(qe))), -0.05, 0.3)
        q = pd.DataFrame({"revenue": rev, "op_income": rev * m, "net_income": rev * m * 0.7,
                          "gross_profit": rev * (m + 0.2), "op_cf": rev * (m + rng.normal(0.03, 0.02, len(qe))),
                          "inventory": rev * rng.uniform(0.3, 0.5, len(qe)), "equity": 3 * rev}, index=qe)
        fy = q[["revenue", "op_income", "net_income", "gross_profit", "op_cf"]].rolling(4).sum().join(
            q[["inventory", "equity"]])
        fy = fy[(fy.index.month == 3) & fy["revenue"].notna()]
        rows += [t.rename_axis("period_end").reset_index().assign(symbol=s, kind=k) for k, t in (("Q", q), ("FY", fy))]
    statements = pd.concat(rows, ignore_index=True)
    statements["first_seen"] = statements["period_end"] + pd.Timedelta(days=45)
    cur = rng.uniform(50, 300, n)
    estimates = pd.DataFrame({"date": cal[-1], "symbol": uni.index, "period": "0y", "current": cur,
                              "d30": cur, "d90": cur * np.exp(rng.normal(0, 0.05, n))})
    return MarketData(panel, topix, uni, overseas, domestic, macro, flows, statements, estimates, synthetic=True)
