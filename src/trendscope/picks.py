"""把各层结论合成选股名单，并按文档第十三章的决策链解释每一只股票。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analysis import Analysis
from .fundamentals import CHECKS, IMPROVING, NEUTRAL, UNKNOWN, WEAKENING
from .indicators import ret
from .screener import EARLY, FOCUS, WATCH, effective_bets
from .trend import STAGE_INFO, Stage, volume_price


@dataclass(frozen=True)
class Step:
    question: str
    passed: bool | None      # None = 数据不足
    detail: str
    if_no: str


@dataclass(frozen=True)
class StockCard:
    symbol: str
    name: str
    date: pd.Timestamp
    steps: list[Step]
    conclusion: str
    volume_price: str
    invalidation: list[str]
    score_parts: dict[str, float]


def _ordered(t: pd.DataFrame) -> pd.DataFrame:
    order = t["层级"].map({FOCUS: 0, WATCH: 1, EARLY: 2})
    fund = t["基本面"].map({IMPROVING: 0, NEUTRAL: 1, UNKNOWN: 1, WEAKENING: 2})
    return t.assign(_o=order, _g=fund).sort_values(
        ["_o", "_g", "评分"], ascending=[True, True, False]).drop(columns=["_o", "_g"])


def _limit(t, cfg):
    t = t[t.groupby(["日期", "行业"]).cumcount() < cfg.max_per_sector]
    return t[t.groupby("日期").cumcount() < cfg.focus_size]


def historical_shortlist(a: Analysis) -> pd.DataFrame:
    """压缩到入池行后批量复用日报排序及行业限额，不逐日构造完整报告。"""
    s = a.screen
    i, j = np.nonzero(s.eligible.to_numpy())
    t = pd.DataFrame({"日期": s.eligible.index[i], "行业": a.data.sectors.to_numpy()[j],
                      "评分": s.score.to_numpy()[i, j], "基本面": a.fundamentals.state.to_numpy()[i, j],
                      "层级": np.where(s.trigger.to_numpy()[i, j], FOCUS, WATCH), "i": i, "j": j})
    best = _limit(_ordered(t), a.config.screen)
    mask = np.zeros(s.eligible.shape, dtype=bool)
    mask[best["i"].to_numpy(), best["j"].to_numpy()] = True
    return pd.DataFrame(mask, index=s.eligible.index, columns=s.eligible.columns)


def pick_table(a: Analysis, date=None) -> pd.DataFrame:
    """完整名单：重点 → 观察 → 提前启动，层内按（基本面状态, 评分）排序。

    基本面走弱不剔除，只降低优先级（文档：否 → 降低优先级）；未知与中性同等对待。
    「共振」= 文档所说最值得研究的组合：基本面改善＋盈利预期上调＋行业走强＋价格趋势向上。
    """
    d = a.resolve(date)
    s, tier = a.screen, a.screen.tier(d)
    syms = tier.index
    row = lambda df: df.loc[d, syms]
    t = pd.DataFrame({
        "层级": tier, "名称": a.data.universe.loc[syms, "name"], "行业": a.data.sectors[syms],
        "行业类型": row(s.sector_kind), "评分": row(s.score), "收盘": row(a.data.stocks.filled.close),
        "阶段": row(a.trend.stage).map(lambda x: STAGE_INFO[Stage(x)][0]),
        "RS20": row(s.rs20), "RS60": row(s.rs60), "跑赢行业": row(s.vs_sector20),
        "抗跌": row(s.down_day_excess) > 0, "悄悄上涨": row(s.quiet_riser), "在池天数": row(s.days_in_pool),
        "买点": row(s.trigger_kind).where(row(s.trigger), ""), "失效价": row(s.invalid_price),
        "基本面": row(a.fundamentals.state), "改善项": row(a.fundamentals.score),
        "预期修正": row(a.fundamentals.revision), "主题": a.data.universe.loc[syms, "themes"].fillna("")}, index=syms)
    t.insert(t.columns.get_loc("预期修正") + 1, "共振", (tier != EARLY) & (t["基本面"] == IMPROVING)
             & (t["预期修正"] > a.config.fundamental.revision_min))
    block = a.market_block.at[d]
    t.insert(0, "日期", d)
    t.insert(2, "开仓初筛", np.where((tier == FOCUS) & (not block), "待账户风控", "仅观察"))
    t["限制原因"] = block if block else np.select([tier == EARLY, tier == WATCH], ["入池条件未齐", "等待买点"], "")
    t["大势评分"] = a.regime.score.at[d]
    t["参考仓位上限"] = a.regime.cap.at[d]
    t = _ordered(t).rename_axis("代码")
    if block:
        t.loc[t["层级"] == FOCUS, "层级"] = WATCH
    return t


def shortlist(a: Analysis, date=None) -> pd.DataFrame:
    """最终精选：从「重点＋观察」中按顺序取，同一行业不超过 max_per_sector 只。"""
    cfg = a.config.screen
    t = pick_table(a, date)
    t = t[t["层级"] != EARLY]
    return _limit(t, cfg)


def concentration(a: Analysis, symbols, date=None) -> tuple[float, dict[str, float]]:
    """(有效独立风险数, 各主题占比)：识别「表面分散、实际集中」。"""
    symbols = list(symbols)
    if not symbols:
        return float("nan"), {}
    d = a.resolve(date)
    r = ret(a.data.stocks.filled.close.loc[:d, symbols].tail(121), 1).iloc[1:]
    counts = pd.Series([t for s in symbols for t in a.data.themes(s)], dtype=object).value_counts()
    return effective_bets(r), {k: v / len(symbols) for k, v in counts.items()}


def stock_card(a: Analysis, symbol: str, date=None) -> StockCard:
    if symbol not in a.data.symbols:
        raise KeyError(f"{symbol} 不在股票池中，请先加入 universe.csv 并重新 fetch")
    d = a.resolve(date)
    s, r = a.screen, a.regime
    at = lambda df: df.at[d, symbol]
    price, invalid = float(at(a.data.stocks.filled.close)), float(at(s.invalid_price))
    fund, fs, rev = at(a.fundamentals.state), at(a.fundamentals.score), at(a.fundamentals.revision)
    up = [n for k, n in CHECKS.items() if at(a.fundamentals.checks[k]) == 1]
    dn = [n for k, n in CHECKS.items() if at(a.fundamentals.checks[k]) == 0]
    stage, sector = Stage(at(a.trend.stage)), a.data.sectors[symbol]
    liquid = bool(at(s.layers["liquid"]))
    steps = [
        Step("大势是否有利于做多？", not bool(a.market_block.at[d]),
             f"评分 {r.score.at[d]:.0f}（{r.band.at[d]}，{r.state.at[d]}）", f"仅观察（{a.market_block.at[d]}）"),
        Step("流动性与历史是否足够？", liquid, f"20 日均成交额门槛 {a.config.screen.min_turnover / 1e8:.0f} 亿日元", "剔除"),
        Step("行业是否正在走强？", bool(at(s.layers["sector_ok"])),
             f"{sector}：{at(s.sector_kind)}，第 {a.sectors.rank.at[d, sector]:.0f} 名", "寻找其他行业"),
        Step("个股是否具备相对强势？", bool(at(s.layers["rs_ok"])),
             f"RS20 {at(s.rs20):+.1%}，RS60 {at(s.rs60):+.1%}，相对行业 {at(s.vs_sector20):+.1%}", "继续筛选"),
        Step("趋势是否处于启动或强化阶段？", bool(at(s.layers["stage_ok"])),
             f"{STAGE_INFO[stage][0]}（{at(a.trend.structure)}）→ {STAGE_INFO[stage][1]}", "等待趋势确认"),
        Step("基本面与预期是否支持？", {IMPROVING: True, WEAKENING: False}.get(fund),
             "没有足够的财务数据" if fund == UNKNOWN else
             f"{fund}（{fs:.0%} 改善）；满足：{'、'.join(up) or '无'}；未满足：{'、'.join(dn) or '无'}；"
             + ("无一致预期" if pd.isna(rev) else f"EPS 预期 90 天 {rev:+.1%}"), "降低优先级"),
        Step("是否出现有效买点？", bool(at(s.trigger)), at(s.trigger_kind) or "无信号", "列入观察，耐心等待"),
    ]
    # 基本面只影响优先级；其余从上到下第一个不通过的步骤决定结论
    blocker = next((x for x in steps if x.passed is False and x.if_no != "降低优先级"), None)
    ok = "重点关注，待账户风控" + {IMPROVING: "", WEAKENING: "（基本面走弱，优先级降低）"}.get(fund, "（基本面未确认）")
    near = bool(price >= at(a.trend.prior_high) * 0.97) if pd.notna(at(a.trend.prior_high)) else False
    vp = volume_price(float(ret(a.data.stocks.filled.close[symbol].loc[:d].tail(2), 1).iloc[-1]),
                      float(at(a.trend.volume_ratio)), breakout=bool(at(a.trend.breakout)), near_high=near)
    return StockCard(symbol, a.data.universe.at[symbol, "name"], d, steps, blocker.if_no if blocker else ok, vp,
                     [f"跌破 {invalid:,.1f}（{invalid / price - 1:+.1%}）", f"{sector} 跌破 MA20 或转为强势衰退",
                      "RS20 与 RS60 同时转负"], {k: float(at(v)) for k, v in s.parts.items()})
