"""P0 行业轮动监测：33 行业强弱、分类、排名变化、资金扩散。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SectorCfg
from .data import MarketData
from .indicators import flag, ma, ret

HORIZONS = (1, 5, 20, 60)
PERSISTENT, EMERGING, FADING, LAGGING = "持续强势", "新兴强势", "强势衰退", "持续弱势"
RECOVERING, NEUTRAL = "修复", "震荡"
ADVICE = {PERSISTENT: "重点研究", EMERGING: "提前观察", FADING: "警惕退出", LAGGING: "降低参与度",
          RECOVERING: "观察能否延续", NEUTRAL: "等待方向"}


@dataclass(frozen=True)
class SectorView:
    index: pd.DataFrame            # 成分股等权指数
    returns: dict[int, pd.DataFrame]
    above_ma20: pd.DataFrame       # 1/0/NaN
    composite: pd.DataFrame        # 0~1，越高越强
    rank: pd.DataFrame             # 1 = 最强
    kind: pd.DataFrame
    turnover_change: pd.DataFrame
    breadth: pd.DataFrame          # 行业内站上 MA20 的比例：资金扩散程度
    leader_spread: pd.DataFrame    # 龙头 20 日涨幅 − 其余成分股：>0 表示资金向龙头集中
    ok: pd.DataFrame               # 「行业是否正在走强」

    def table(self, date) -> pd.DataFrame:
        t = pd.DataFrame({f"{h}日": self.returns[h].loc[date] for h in HORIZONS})
        t["成交额变化"] = self.turnover_change.loc[date]
        t["站上MA20占比"] = self.breadth.loc[date]
        t["龙头超额"] = self.leader_spread.loc[date]
        t["类型"] = self.kind.loc[date]
        t["排名"] = self.rank.loc[date]
        return t.dropna(subset=["排名"]).astype({"排名": int}).sort_values("排名")

    def rank_history(self, date, weeks: int = 5) -> pd.DataFrame:
        """最近几周的排名轨迹，如 28 → 21 → 13 → 6 → 2；「提升」为正表示排名上升。"""
        pos = self.rank.index.get_loc(date)
        rows = [pos - 5 * k for k in range(weeks - 1, -1, -1) if pos - 5 * k >= 0]
        h = self.rank.iloc[rows].T.dropna().astype(int)
        h.columns = [d.strftime("%m-%d") for d in h.columns]
        h["提升"] = h.iloc[:, 0] - h.iloc[:, -1]
        return h.sort_values("提升", ascending=False)


def compute_sectors(data: MarketData, cfg: SectorCfg) -> SectorView:
    p = data.stocks.filled
    sec = data.sectors
    group = lambda df, how: getattr(df.T.groupby(sec), how)().T

    r1 = ret(p.close, 1)
    daily = group(r1, "mean")
    index = (1 + daily.fillna(0)).cumprod().where(daily.notna().cummax())
    returns = {h: ret(index, h) for h in HORIZONS}
    pct = {h: returns[h].rank(axis=1, pct=True) for h in (5, 20, 60)}
    composite = sum(pct[h] * w for h, w in cfg.rank_weights.items()) / sum(cfg.rank_weights.values())
    rank = composite.rank(axis=1, ascending=False, method="first")

    hi, lo = cfg.strong_pct, cfg.weak_pct
    p5, p20, p60 = pct[5], pct[20], pct[60]
    conds = [
        (p5 >= hi) & (p20 >= hi) & (p60 >= hi),
        (p5 >= hi) & (p20 >= hi) & (p60 < hi) & (p60 > lo),
        (p60 >= hi) & (p5 <= 0.5) & (p20 < hi),
        (p5 <= lo) & (p20 <= lo) & (p60 <= lo),
        (p60 <= lo) & (p20 > lo) & (p5 > 0.5) & (returns[20] > 0),
    ]
    kind = pd.DataFrame(np.select([c.to_numpy() for c in conds],
                                  [PERSISTENT, EMERGING, FADING, LAGGING, RECOVERING], NEUTRAL),
                        index=index.index, columns=index.columns).where(p60.notna(), "未知")

    turnover = group(data.stocks.turnover, "sum")
    m = ma(index, 20)
    above = flag(index > m, m)
    sm = ma(p.close, 20)
    breadth = group(flag(p.close > sm, sm), "mean")

    # 龙头 = 行业内 60 日平均成交额最大者（事前可知，不使用当日涨幅挑选）
    size = data.stocks.turnover.rolling(60, min_periods=60).mean()
    leader = size.T.groupby(sec).rank(ascending=False, method="first").T == 1
    r20 = ret(p.close, 20)
    spread = group(r20.where(leader), "mean") - group(r20.where(~leader), "mean")

    strong = kind.isin([PERSISTENT, EMERGING]) | ((rank <= cfg.top_n) & (kind != FADING))
    return SectorView(index, returns, above, composite, rank, kind,
                      ma(turnover, 5) / ma(turnover, 20).shift(5) - 1, breadth, spread, strong & (above == 1))
