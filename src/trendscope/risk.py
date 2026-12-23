"""日线多头研究预算。所有限额共用同一个账户，按精选顺序依次预留。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
import math

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .analysis import Analysis
from .picks import shortlist
from .screener import FOCUS
from .trend import Stage


class Position(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    shares: int = Field(gt=0, strict=True)
    stop: float = Field(gt=0)


class Account(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    as_of: date
    equity: float = Field(gt=0)
    peak: float = Field(gt=0)
    previous: float = Field(gt=0)
    positions: dict[str, Position]

    @model_validator(mode="after")
    def check_peak(self):
        if self.peak < max(self.equity, self.previous):
            raise ValueError("历史净值峰值不能小于当前或前日净值")
        return self


@dataclass
class Budget:
    equity: float
    cap: float
    gross: float = 0
    risk: float = 0
    stocks: Counter = field(default_factory=Counter)
    sectors: Counter = field(default_factory=Counter)
    themes: Counter = field(default_factory=Counter)
    blocks: list[str] = field(default_factory=list)

    def reserve(self, a, symbol, value, loss):
        self.gross += value
        self.risk += loss
        self.stocks[symbol] += value
        self.sectors[a.data.universe.at[symbol, "sector"]] += value
        for theme in a.data.themes(symbol) or ("未分类",):
            self.themes[theme] += value

    def size(self, a, symbol, price, stop, cash):
        cfg = a.config.risk
        if self.blocks:
            return 0, "、".join(self.blocks)
        if symbol in self.stocks:
            return 0, "已有持仓"
        if len(self.stocks) >= cfg.max_positions:
            return 0, "持仓数上限"
        if not (math.isfinite(price) and 0 < stop < price):
            return 0, "价格或失效价无效"
        fee = a.config.validate_.cost_bps / 10000
        unit = price * (1 + fee)
        loss = unit - stop * (1 - fee)
        sector = a.data.universe.at[symbol, "sector"]
        limits = {
            "可用现金": cash / unit,
            "仓位上限": (self.cap - self.gross) / unit,
            "单股上限": cfg.max_stock * self.equity / unit,
            "行业上限": (cfg.max_sector * self.equity - self.sectors[sector]) / unit,
            "单笔风险": cfg.per_trade * self.equity / loss,
            "总风险": (cfg.max_total_risk * self.equity - self.risk) / loss,
        }
        for theme in a.data.themes(symbol) or ("未分类",):
            limits[f"主题上限（{theme}）"] = (cfg.max_theme * self.equity - self.themes[theme]) / unit
        reason = min(limits, key=limits.get)
        shares = max(0, math.floor(limits[reason] / cfg.lot)) * cfg.lot
        if shares:
            self.reserve(a, symbol, shares * unit, shares * loss)
        return shares, reason


def budget(a: Analysis, d, account: Account) -> Budget:
    if d.date() != account.as_of:
        raise ValueError("账户日期必须与行情交易日一致")
    cfg = a.config.risk
    nav = account.equity
    b = Budget(nav, nav * min(1.0, a.regime.cap.at[d]))
    if a.market_block.at[d]:
        b.blocks.append(a.market_block.at[d])
    if nav <= account.peak * (1 - cfg.max_drawdown):
        b.blocks.append("回撤熔断")
    if nav <= account.previous * (1 - cfg.max_day_loss):
        b.blocks.append("日亏损熔断")
    fee = a.config.validate_.cost_bps / 10000
    for sym, pos in account.positions.items():
        if sym not in a.data.stocks.close.columns:
            raise ValueError(f"持仓 {sym} 不在行情中，无法估算账户风险")
        price = a.data.stocks.close.at[d, sym]
        if not (math.isfinite(price) and price > 0 and a.data.stocks.volume.at[d, sym] > 0):
            raise ValueError(f"持仓 {sym} 缺少有效行情，停止计算")
        value = price * pos.shares
        b.reserve(a, sym, value, max(0, value - pos.stop * pos.shares * (1 - fee)))
        if price <= pos.stop:
            b.blocks.append(f"{sym} 已触及止损")
        if a.trend.stage.at[d, sym] in (Stage.BREAKDOWN, Stage.DOWNTREND):
            b.blocks.append(f"{sym} 趋势破坏或下降")
        if value > cfg.max_stock * nav:
            b.blocks.append(f"{sym} 超单股上限")
    if b.gross > b.cap:
        b.blocks.append("总敞口超限")
    if b.risk >= nav * cfg.max_total_risk:
        b.blocks.append("总风险超限")
    if any(v > cfg.max_sector * nav for v in b.sectors.values()):
        b.blocks.append("行业集中超限")
    if any(v > cfg.max_theme * nav for v in b.themes.values()):
        b.blocks.append("主题集中超限")
    return b


def risk_plan(a: Analysis, account: Account) -> str:
    d = a.resolve(account.as_of)
    b = budget(a, d, account)
    lines = [f"多头风险预算 · {d.date()} · {'合成演示' if a.data.synthetic else '研究模拟'}",
             f"净资产 {b.equity:,.0f} 日元，现有敞口 {b.gross/b.equity:.1%}，参考上限 {b.cap/b.equity:.1%}",
             f"持仓至止损预计风险 {b.risk:,.0f}，回撤 {1-b.equity/account.peak:.1%}，日收益 {b.equity/account.previous-1:+.1%}"]
    if b.blocks:
        lines.append("暂停新增：" + "、".join(b.blocks))
    for sym, row in shortlist(a, d).iterrows():
        if row["层级"] == FOCUS:
            qty, reason = b.size(a, sym, row["收盘"], row["失效价"], b.equity - b.gross)
            lines.append(f"{sym} 参考 {row['收盘']:,.2f}，失效 {row['失效价']:,.2f}，模拟 {qty} 股，限制因素 {reason}")
    lines += [f"预留后敞口（含买入成本）{b.gross/b.equity:.1%}，预计总风险 {b.risk/b.equity:.2%}",
              "按收盘价预估，未分类主题合并限额。跳空或停牌可使损失超过预算。只模拟，不下单。"]
    return "\n".join(lines)
