"""第一、二层：宏观环境。关注变化方向而非绝对水平。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import MarketData

QUARTER = 63
MACRO_STALE = 70  # 月度数据允许沿用的交易日数


@dataclass(frozen=True)
class CyclePhase:
    name: str
    beneficiaries: str


_PHASES = {
    (True, False): CyclePhase("复苏期", "科技、消费、成长股"),
    (True, True): CyclePhase("过热期", "资源、能源、周期股"),
    (False, True): CyclePhase("滞胀期", "部分资源股、防御性资产"),
    (False, False): CyclePhase("衰退期", "高质量债券、防御股、现金"),
}
UNKNOWN = CyclePhase("未知", "缺少增长或通胀数据，请维护 data/manual/macro.csv")


def classify_cycle(growth_change: float, inflation_change: float) -> CyclePhase:
    if pd.isna(growth_change) or pd.isna(inflation_change):
        return UNKNOWN
    return _PHASES[growth_change > 0, inflation_change > 0]


def cycle_at(data: MarketData, date) -> CyclePhase:
    chg = lambda c: data.aligned("macro", c, MACRO_STALE).diff(QUARTER).get(date, float("nan"))
    return classify_cycle(chg("global_growth"), chg("inflation"))


def policy_easing(data: MarketData) -> pd.Series:
    """1/0/NaN。手工填写的 policy_stance(-1/0/1) 优先；否则看美日政策利率半年合计变动是否为降。"""
    stance = data.aligned("macro", "policy_stance", MACRO_STALE)
    change = sum(data.aligned("macro", c, 140).diff(2 * QUARTER) for c in ("us_policy_rate", "jp_policy_rate"))
    auto = (change < 0).astype(float).where(change.notna())
    return (stance > 0).astype(float).where(stance.notna(), auto)


def growth_improving(data: MarketData) -> pd.Series:
    """全球增长先行指标（如 OECD CLI、全球 PMI）较一季度前上升。"""
    chg = data.aligned("macro", "global_growth", MACRO_STALE).diff(QUARTER)
    return (chg > 0).astype(float).where(chg.notna())
