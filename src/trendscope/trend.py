"""第三、五层：价格结构、均线排列、量价关系、趋势七阶段。"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import pandas as pd

from .config import TrendCfg
from .data import Panel
from .indicators import atr, ma, pivots, ret


class Stage(IntEnum):
    UNDEFINED = 0
    BASE = 1
    START = 2
    STRENGTHEN = 3
    ACCELERATE = 4
    DISTRIBUTE = 5
    BREAKDOWN = 6
    DOWNTREND = 7


STAGE_INFO = {
    Stage.UNDEFINED: ("方向不明", "等待"), Stage.BASE: ("底部筑底", "观察"),
    Stage.START: ("趋势启动", "小仓试错"), Stage.STRENGTHEN: ("趋势强化", "按计划增加仓位"),
    Stage.ACCELERATE: ("加速上涨", "持有并保护利润"), Stage.DISTRIBUTE: ("高位分歧", "逐步降低风险"),
    Stage.BREAKDOWN: ("趋势破坏", "按规则退出"), Stage.DOWNTREND: ("下降趋势", "防守、等待"),
}
UP, DOWN, RANGE, TURN = "上升趋势", "下降趋势", "震荡趋势", "趋势转变"


@dataclass(frozen=True)
class TrendView:
    ma20: pd.DataFrame
    ma60: pd.DataFrame
    ma200: pd.DataFrame
    atr: pd.DataFrame
    structure: pd.DataFrame
    bull_aligned: pd.DataFrame
    bear_aligned: pd.DataFrame
    swing_low: pd.DataFrame
    prior_high: pd.DataFrame      # 不含当日的前 60 日最高价
    volume_ratio: pd.DataFrame    # 当日量 / 前 20 日均量
    breakout: pd.DataFrame
    stage: pd.DataFrame


def compute_trend(panel: Panel, cfg: TrendCfg) -> TrendView:
    p = panel.filled
    c = p.close
    m20, m60, m200 = ma(c, 20), ma(c, 60), ma(c, 200)
    up20, up60, up200 = (m.diff(cfg.slope_days) > 0 for m in (m20, m60, m200))
    dn20, dn60, dn200 = (m.diff(cfg.slope_days) < 0 for m in (m20, m60, m200))
    a = atr(p.high, p.low, c, 20)

    # 价格结构：最近两个已确认高点/低点
    h1, h0 = pivots(p.high, cfg.pivot_window, "high")
    l1, l0 = pivots(p.low, cfg.pivot_window, "low")
    tol = cfg.flat_tolerance
    hh, hl = h1 > h0 * (1 + tol), l1 > l0 * (1 + tol)
    lh, ll = h1 < h0 * (1 - tol), l1 < l0 * (1 - tol)
    structure = pd.DataFrame(np.select(
        [(hh & hl & (c < l1)) | (lh & ll & (c > h1)), hh & hl, lh & ll], [TURN, UP, DOWN], RANGE),
        index=c.index, columns=c.columns).where(h0.notna() & l0.notna(), "未知")

    bull = (c > m20) & (m20 > m60) & (m60 > m200) & up20 & up60 & up200
    bear = (c < m20) & (m20 < m60) & (m60 < m200) & dn20 & dn60 & dn200

    n = cfg.breakout_window
    prior = p.high.rolling(n, min_periods=n).max().shift(1)
    vr = p.volume / ma(p.volume, 20).shift(1).replace(0, np.nan)
    breakout = (c > prior) & (c.shift(1) <= prior.shift(1)) & (vr >= cfg.breakout_volume)
    recent_break = breakout.astype(float).rolling(cfg.start_max_age, min_periods=1).max() == 1

    peak250 = c.rolling(250, min_periods=120).max()
    r10, r20, r60 = ret(c, 10), ret(c, 20), ret(c, 60)
    flat60 = (m60 / m60.shift(20) - 1).abs() < 0.03
    fresh = m60.shift(20) / m60.shift(60) - 1 < 0.05        # 突破前没有长期大涨 → 是「启动」而不是中途新高
    was_up = ((c > m60) & up60).astype(float).rolling(20, min_periods=1).max() == 1
    vol_expand = r1_vol(c, 20) > r1_vol(c, 60)

    # 自上而下匹配第一条成立的规则：先识别风险，再识别机会
    rules = [
        (Stage.BREAKDOWN, was_up & (c < m20) & ((c < m60) | (c < l1))),
        (Stage.DOWNTREND, (c < m60) & (m20 < m60) & dn60),
        (Stage.DISTRIBUTE, (c > peak250 * 0.90) & (r60.shift(5) > cfg.climax_ret60) & (r10.abs() < 0.03)
         & (ma(p.volume, 5) / ma(p.volume, 60) > cfg.climax_volume)),
        (Stage.ACCELERATE, (c > m20) & (m20 > m60) & (r20 > cfg.accel_ret20) & vol_expand
         & ((c - m20) / a > cfg.accel_ext_atr)),
        (Stage.START, recent_break & (c > m20) & (c > m60) & fresh),
        (Stage.STRENGTHEN, (c > m60) & (m20 > m60) & up60),
        (Stage.BASE, (c < peak250 * (1 - cfg.base_drawdown)) & flat60),
    ]
    stage = pd.DataFrame(np.select([r.to_numpy() for _, r in rules], [int(s) for s, _ in rules], 0),
                         index=c.index, columns=c.columns).where(m60.notna(), 0).astype(int)
    return TrendView(m20, m60, m200, a, structure, bull, bear, l1, prior, vr, breakout, stage)


def r1_vol(c, n):
    return ret(c, 1).rolling(n, min_periods=n).std()


def volume_price(price_change: float, volume_ratio: float, *, breakout: bool = False, near_high: bool = False,
                 flat: float = 0.005) -> str:
    """文档第五章量价表。只描述可能含义，单靠量价不能断定机构方向。"""
    if pd.isna(price_change) or pd.isna(volume_ratio):
        return "数据不足"
    if breakout and volume_ratio >= 1.2:
        return "放量突破：突破获得成交支持"
    if near_high and price_change < flat and volume_ratio >= 2:
        return "高位巨量滞涨：警惕趋势衰退"
    heavy = "放量" if volume_ratio >= 1.2 else "缩量" if volume_ratio <= 0.8 else "平量"
    move = "上涨" if price_change > flat else "下跌" if price_change < -flat else "横盘"
    note = {("上涨", "放量"): "买盘积极，趋势可能强化", ("上涨", "缩量"): "抛压较小或追涨意愿不足",
            ("下跌", "放量"): "抛压加大或集中换手", ("下跌", "缩量"): "抛压减弱或缺乏买盘",
            ("横盘", "放量"): "多空分歧加剧"}.get((move, heavy), "无特别信号")
    return f"{heavy}{move}：{note}"
