"""第六层：盈利×估值分解、预期差、基本面趋势。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FundamentalCfg
from .data import MarketData

# 文档第五章第 5 节的检查项。订单与产品价格没有免费数据源，未纳入。
CHECKS = {"revenue_accel": "营收增长率改善", "op_accel": "营业利润增长率改善", "ni_accel": "净利润增长率改善",
          "gross_margin_up": "毛利率提升", "roe_up": "ROE提升", "op_cf_up": "经营现金流改善", "inventory_down": "库存占营收下降"}
REVISION_RANGE = (0.55, 2.0)
IMPROVING, NEUTRAL, WEAKENING, UNKNOWN = "改善", "中性", "走弱", "未知"


@dataclass(frozen=True)
class FundamentalView:
    score: pd.DataFrame              # 可用检查项中「正在改善」的比例 0~1
    checks: dict[str, pd.DataFrame]  # 1/0/NaN
    state: pd.DataFrame              # 改善/中性/走弱/未知
    revision: pd.DataFrame           # 一致预期 EPS 较 90 天前的变化


@dataclass(frozen=True)
class PriceDecomposition:
    price0: float
    price1: float
    total: float
    eps_effect: float
    pe_effect: float
    label: str


def decompose_price(eps0: float, pe0: float, eps1: float, pe1: float) -> PriceDecomposition:
    """股价 = EPS × PE。总涨幅 = (1+盈利变化)(1+估值变化) − 1。"""
    if min(eps0, pe0) <= 0:
        raise ValueError("EPS 或 PE 非正时 PE 分解没有意义，请改用 PS/EV 等口径")
    e, v = eps1 / eps0 - 1, pe1 / pe0 - 1
    label = ("戴维斯双击" if e > 0 and v > 0 else "戴维斯双杀" if e < 0 and v < 0 else
             "盈利增长但估值下降" if e > 0 > v else "盈利下降但估值提升" if e < 0 < v else
             "盈利驱动" if e else "估值驱动" if v else "不变")
    return PriceDecomposition(eps0 * pe0, eps1 * pe1, (1 + e) * (1 + v) - 1, e, v, label)


def expectation_gap(expected_growth: float, actual_growth: float) -> tuple[float, str]:
    """预期差：决定股价反应的是实际与预期之差，不是增长本身。"""
    gap = actual_growth - expected_growth
    return gap, "超预期" if gap > 0 else "低于预期" if gap < 0 else "符合预期"


def _ratio(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return (a / b).where(b > 0)


def _up(now: pd.DataFrame, before: pd.DataFrame, sign: int = 1) -> pd.DataFrame:
    return ((now - before) * sign > 0).astype(float).where(now.notna() & before.notna())


def _growth(x: pd.DataFrame) -> pd.DataFrame:
    """同比。分母取绝对值，使「亏损收窄」「扭亏」为正。"""
    prev = x.shift(12)
    return ((x - prev) / prev.abs()).where(prev != 0)


def statement_checks(st: pd.DataFrame) -> pd.DataFrame:
    """每只股票每期的检查结果（1/0/NaN），列为 symbol, period_end, kind, *CHECKS。

    所有股票摊到同一张「月末×股票」表上，同比即上移 12 行：决算期变更或缺期自然得到 NaN，
    不会错配到别的期间。年度与单季各算各的同比，季节性不会混入。
    单季增速与此前最近一个年度的增速比较：季度历史只有约 5 期，不足以做「同比的同比」。
    """
    flows = {"revenue_accel": "revenue", "op_accel": "op_income", "ni_accel": "net_income"}
    st = st.assign(period_end=st["period_end"] + pd.offsets.MonthEnd(0)).drop_duplicates(
        ["symbol", "period_end", "kind"], keep="last")
    months = pd.date_range(st["period_end"].min(), st["period_end"].max(), freq="ME", name="period_end")
    syms = pd.Index(sorted(st["symbol"].unique()), name="symbol")

    def wide(kind: str):
        g = st[st["kind"] == kind].set_index(["period_end", "symbol"])
        return lambda col: g[col].astype(float).unstack().reindex(index=months, columns=syms)

    fy, q = wide("FY"), wide("Q")
    margin = lambda f: _ratio(f("gross_profit"), f("revenue"))
    stock = lambda f: _ratio(f("inventory"), f("revenue"))
    yoy_up = lambda x, sign=1: _up(x, x.shift(12), sign)
    annual, quarter = {}, {}
    for name, col in flows.items():
        g = _growth(fy(col))
        annual[name] = yoy_up(g)
        quarter[name] = _up(_growth(q(col)), g.ffill(limit=13).shift(1))    # shift：只用该季之前结束的年度
    for out, f in ((annual, fy), (quarter, q)):
        out["gross_margin_up"] = yoy_up(margin(f))
        out["inventory_down"] = yoy_up(stock(f), -1)
    annual["roe_up"] = yoy_up(_ratio(fy("net_income"), fy("equity")))
    annual["op_cf_up"] = yoy_up(fy("op_cf"))
    parts = [pd.DataFrame({k: v.stack(future_stack=True) for k, v in d.items()}).assign(kind=kind)
             for kind, d in (("FY", annual), ("Q", quarter))]
    long = pd.concat(parts).reset_index().reindex(columns=["symbol", "period_end", "kind", *CHECKS])
    keys = pd.MultiIndex.from_frame(st[["symbol", "period_end", "kind"]])
    long = long[pd.MultiIndex.from_frame(long[["symbol", "period_end", "kind"]]).isin(keys)]
    return long.sort_values(["symbol", "period_end", "kind"]).reset_index(drop=True)


def compute_fundamentals(data: MarketData, cfg: FundamentalCfg) -> FundamentalView:
    cal, syms = data.calendar, data.symbols
    blank = lambda: pd.DataFrame(np.nan, index=cal, columns=syms)
    st = data.statements
    st = st[st["symbol"].isin(syms)] if len(st) else st
    checks = {k: blank() for k in CHECKS}
    if len(st):
        t = statement_checks(st)
        keys = ["symbol", "period_end", "kind"]
        seen = st.assign(period_end=st["period_end"] + pd.offsets.MonthEnd(0)).groupby(
            keys)["first_seen"].min().rename("seen")
        t = t.join(seen, on=keys)
        estimate = t["period_end"] + pd.Timedelta(days=cfg.lag_days)
        if cfg.availability == "estimated":
            t["eff"] = pd.concat([estimate, t["seen"]], axis=1).min(axis=1)
        else:
            # 首次抓取可能批量补历史。后到的上一年度数据不能影响较早的同比。
            t = t.dropna(subset=["seen"]).sort_values(["symbol", "period_end", "kind"])
            t["eff"] = t.groupby("symbol")["seen"].cummax()
        t = t[t["eff"] <= cal[-1]]
        # 历史补录不刷新陈旧报表的有效期。
        t["fresh_from"] = pd.concat([estimate, t["eff"]], axis=1).min(axis=1)
        days = np.asarray(cal, dtype="datetime64[ns]")[:, None]
        for k in CHECKS:
            # 同一生效日先年度后单季、先旧后新，取最后一个有值的
            v = t.dropna(subset=[k]).sort_values(["eff", "period_end", "kind"], kind="stable")
            v = v.drop_duplicates(["symbol", "eff"], keep="last")
            if v.empty:
                continue
            w = v.pivot(index="eff", columns="symbol", values=k)
            stamp = v.pivot(index="eff", columns="symbol", values="fresh_from")
            at = lambda x: x.ffill().reindex(cal, method="ffill").reindex(columns=syms)
            age = days - at(stamp).to_numpy(dtype="datetime64[ns]")
            fresh = age <= np.timedelta64(cfg.stale_days, "D")
            checks[k] = at(w).where(fresh).rename_axis(columns=None)
    n = sum(c.notna().astype(int) for c in checks.values())
    score = (sum(c.fillna(0) for c in checks.values()) / n).where(n >= cfg.min_checks)

    rev = blank()
    e = data.estimates
    if len(e):
        ok = e[(e["d90"] > 0) & (e["current"] > 0)]
        ratio = ok["current"] / ok["d90"]
        # 超出此范围多为基数接近 0 或股票拆分（1:2 拆分恰好显示为 -50%），当作没有数据
        ratio = ratio.where(ratio.between(*REVISION_RANGE))
        r = (ratio - 1).groupby([ok["date"], ok["symbol"]]).mean().unstack()
        rev = r.reindex(cal.union(r.index)).ffill(limit=30).reindex(index=cal, columns=syms).rename_axis(columns=None)

    down = rev < -cfg.revision_min
    state = pd.DataFrame(np.select(
        [score.isna().to_numpy(), ((score >= cfg.improve_min) & ~down).to_numpy(),
         ((score <= cfg.weak_max) | (down & (score < cfg.improve_min))).to_numpy()],
        [UNKNOWN, IMPROVING, WEAKENING], NEUTRAL), index=cal, columns=syms)
    return FundamentalView(score, checks, state, rev)
