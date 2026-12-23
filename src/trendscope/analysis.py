"""一次性计算全部分析层。日报、选股、验证都读取同一个 Analysis，保证口径一致。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import pandas as pd

from .config import Config, load_config
from .data import MarketData
from .fundamentals import FundamentalView, compute_fundamentals
from .regime import RegimeView, compute_regime
from .screener import ScreenView, compute_screen
from .sector import SectorView, compute_sectors
from .trend import TrendView, compute_trend


@dataclass(frozen=True)
class Analysis:
    data: MarketData
    config: Config
    regime: RegimeView
    sectors: SectorView
    trend: TrendView
    screen: ScreenView
    fundamentals: FundamentalView

    @classmethod
    def run(cls, data: MarketData, config: Config | None = None) -> "Analysis":
        config = config or load_config()
        sectors = compute_sectors(data, config.sector)
        trend = compute_trend(data.stocks, config.trend)
        fund = compute_fundamentals(data, config.fundamental)
        return cls(data, config, compute_regime(data, sectors, config), sectors, trend,
                   compute_screen(data, sectors, trend, config), fund)

    @property
    def last_date(self) -> pd.Timestamp:
        return self.data.calendar[-1]

    @cached_property
    def market_block(self) -> pd.Series:
        """单一市场准入规则，空字符串表示可继续审核个股。"""
        r = self.regime
        reason = pd.Series("", index=self.data.calendar, dtype=object)
        reason[r.score < self.config.risk.min_score] = "大势低于门槛"
        reason[r.cap <= 0] = "仓位上限为零"
        reason[r.risk_state == "高风险"] = "市场风险过高"
        reason[r.risk_state == "未知"] = "风险指标不全"
        reason[r.state == "未知"] = "历史不足"
        reason[r.coverage < r.cfg.min_coverage] = "评分覆盖不足"
        reason[~(self.data.topix["volume"] > 0)] = "基准无有效成交"
        return reason

    def resolve(self, date=None) -> pd.Timestamp:
        """把任意日期落到最近的（不晚于它的）交易日。"""
        if date is None:
            return self.last_date
        cal = self.data.calendar
        i = cal.searchsorted(pd.Timestamp(date), side="right") - 1
        if i < 0:
            raise ValueError(f"{date} 早于数据起点 {cal[0].date()}")
        return cal[i]
