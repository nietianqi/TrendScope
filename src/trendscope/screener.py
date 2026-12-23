"""P1 个股趋势筛选：寻找持续走强、提前启动的股票。

漏斗：流动性 → 趋势阶段 → 行业走强 → 相对强势 → 买点。每层都保留独立的布尔表，
便于解释「为什么入选 / 为什么被移出」，也便于 validation.py 逐层检验增量价值。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .data import MarketData
from .indicators import relative_strength, ret, rolling_drawdown
from .sector import EMERGING, RECOVERING, SectorView
from .trend import Stage, TrendView

FOCUS, WATCH, EARLY = "重点", "观察", "提前启动"
LAYER_NAMES = {"liquid": "流动性", "stage_ok": "趋势阶段", "sector_ok": "行业走强", "rs_ok": "相对强势"}


@dataclass(frozen=True)
class ScreenView:
    rs20: pd.DataFrame
    rs60: pd.DataFrame
    vs_sector20: pd.DataFrame      # 相对所在行业的 20 日超额
    down_day_excess: pd.DataFrame  # TOPIX 下跌日的平均超额：>0 表示抗跌
    quiet_riser: pd.DataFrame      # 没有暴涨、回撤小、持续跑赢
    layers: dict[str, pd.DataFrame]
    sector_kind: pd.DataFrame
    eligible: pd.DataFrame         # 四层全部通过 = 进入股票池
    days_in_pool: pd.DataFrame     # 连续在池天数：持续性
    trigger: pd.DataFrame          # 当日出现买点
    trigger_kind: pd.DataFrame
    invalid_price: pd.DataFrame    # 跌破即说明判断错误的价位
    early: pd.DataFrame            # 行业刚转强、个股刚跑赢，尚未满足全部条件
    score: pd.DataFrame
    parts: dict[str, pd.DataFrame]  # 评分构成（0~1 分位）

    def tier(self, date) -> pd.Series:
        t = pd.Series("", index=self.eligible.columns)
        t[self.early.loc[date]] = EARLY
        t[self.eligible.loc[date]] = WATCH
        t[self.eligible.loc[date] & self.trigger.loc[date]] = FOCUS
        return t[t != ""]

    def changes(self, date, prev) -> tuple[list[str], dict[str, str]]:
        """(新进入的代码, {移出的代码: 没有通过的层})。"""
        now, old = self.eligible.loc[date], self.eligible.loc[prev]
        out = {s: "、".join(LAYER_NAMES[k] for k, v in self.layers.items() if not v.at[date, s])
               for s in now.index[old & ~now]}
        return list(now.index[now & ~old]), out


def compute_screen(data: MarketData, sectors: SectorView, trend: TrendView, config: Config) -> ScreenView:
    cfg = config.screen
    p = data.stocks.filled
    c, bench = p.close, data.topix["close"]
    sec = data.sectors

    def spread(df):  # 行业表 → 个股表
        out = df[sec.to_numpy()].copy()
        out.columns = c.columns
        return out

    rs20, rs60 = relative_strength(c, bench, 20), relative_strength(c, bench, 60)
    kind = spread(sectors.kind)
    excess = ret(c, 1).sub(ret(bench, 1), axis=0)
    down_excess = excess.where(ret(bench, 1) < 0, axis=0).rolling(60, min_periods=15).mean()
    quiet = ((rs60 > 0) & (ret(c, 60) > 0) & (rolling_drawdown(c, 60) <= cfg.quiet_max_drawdown)
             & (ret(c, 1).rolling(60, min_periods=60).max() <= cfg.quiet_max_day))

    adv = data.stocks.turnover.rolling(20, min_periods=20).mean()
    layers = {
        "liquid": (adv >= cfg.min_turnover) & (data.stocks.close.notna().cumsum() >= cfg.min_history)
                  & (data.stocks.close > 0) & (data.stocks.volume > 0),
        "stage_ok": trend.stage.isin(cfg.stages),
        "sector_ok": spread(sectors.ok),
        "rs_ok": (rs20 > 0) & (rs60 > 0),
    }
    eligible = layers["liquid"] & layers["stage_ok"] & layers["sector_ok"] & layers["rs_ok"]
    e = eligible.astype(int)
    run = e.cumsum()
    days = run - run.where(e == 0).ffill().fillna(0)

    pullback = ((trend.stage == Stage.STRENGTHEN) & (p.low.rolling(3).min() <= trend.ma20 * 1.01)
                & (c > trend.ma20) & (c > p.high.shift(1)))
    trig = pd.DataFrame(np.select([trend.breakout.to_numpy(), pullback.to_numpy()],
                                  ["放量突破", "回调企稳"], ""), index=c.index, columns=c.columns)
    # 失效价优先用已确认的前低；距离不合理（<1 或 >3 ATR）时改用 ATR
    dist = (c - trend.swing_low) / trend.atr
    invalid = trend.swing_low.where((dist >= 1) & (dist <= 3), c - cfg.atr_invalid * trend.atr)
    trigger = (trig != "") & (invalid > 0) & (invalid < c) & ((c - invalid) / c <= cfg.max_invalid_pct)

    early = (layers["liquid"] & ~eligible & kind.isin([EMERGING, RECOVERING]) & (c > trend.ma20) & (rs20 > 0)
             & trend.stage.isin([Stage.UNDEFINED, Stage.BASE, Stage.START, Stage.STRENGTHEN]))

    near_high = c / p.high.rolling(250, min_periods=120).max()
    parts = {"rs20": rs20.rank(axis=1, pct=True), "rs60": rs60.rank(axis=1, pct=True),
             "sector": spread(sectors.composite), "near_high": near_high.rank(axis=1, pct=True)}
    w = cfg.score_weights
    score = 100 * sum(parts[k] * v for k, v in w.items()) / sum(w.values())
    return ScreenView(rs20, rs60, ret(c, 20) - spread(sectors.returns[20]), down_excess, quiet, layers, kind,
                      eligible, days.astype(int), trigger, trig, invalid, early, score, parts)


def effective_bets(returns: pd.DataFrame) -> float:
    """等权持有这些股票时的有效独立风险数：协方差特征值的 (Σλ)²/Σλ²。

    6 只同受 AI 资本开支驱动的股票，结果会接近 1 而不是 6。
    """
    r = returns.dropna()
    if r.shape[1] == 0 or len(r) < 20:
        return float("nan")
    lam = np.clip(np.linalg.eigvalsh(np.atleast_2d(np.cov(r.to_numpy().T))), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else float("nan")
