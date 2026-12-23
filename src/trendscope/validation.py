"""选股信号有效性检验：只问「选出来的股票之后有没有跑赢」，不模拟下单与资金管理。

口径：t 日收盘选出，从 t+1 开盘价量到 t+1+h 开盘价，减去同期股票池等权平均（选股能力）与 TOPIX。
统计：每个选股日先对入选股票取平均，再在日期间统计；相邻日期的持有期大量重叠，
因此 t 值用 Newey-West（滞后 h 日）修正，否则会严重夸大显著性。独立样本少于约 20 个时 t 值仍偏乐观。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import Analysis
from .fundamentals import IMPROVING, NEUTRAL, UNKNOWN, WEAKENING
from .regime import LABELS
from .picks import historical_shortlist
from .screener import LAYER_NAMES
from .trend import STAGE_INFO, Stage

WARMUP = 220
MIN_NAMES = 10      # 计算截面 IC 至少需要的股票数
MIN_COVERAGE = 0.5  # 基本面检验只用「过半股票有评级」的日期：财报历史早期只覆盖少数股票，会扭曲结果


def forward_returns(a: Analysis, h: int) -> tuple[pd.DataFrame, pd.Series]:
    if h < 1:
        raise ValueError("持有期必须大于零")
    p, index = a.data.stocks, a.data.topix
    o = p.open.where((p.volume > 0) & (p.open > 0))
    b = index.open.where((index.volume > 0) & (index.open > 0))
    return o.shift(-1 - h) / o.shift(-1) - 1, b.shift(-1 - h) / b.shift(-1) - 1


def newey_west_t(x: pd.Series, lag: int) -> float:
    """均值是否为 0 的 t 值，Bartlett 核修正自相关。"""
    v = x.to_numpy(dtype=float)
    n = len(v)
    if n < 2 * lag + 2:
        return float("nan")
    e = v - v.mean()
    s = e @ e + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) for k in range(1, lag + 1))
    return float(v.mean() / np.sqrt(s / n / n)) if s > 1e-18 * n else float("nan")


def _evaluate(mask: pd.DataFrame, fwd: pd.DataFrame, base: pd.Series, bench: pd.Series, h: int) -> dict:
    f = fwd.to_numpy()
    use = mask.to_numpy(dtype=bool) & np.isfinite(f)
    n = use.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(use, f, 0.0).sum(axis=1) / n
    day = pd.Series(mean - base.to_numpy(), fwd.index).dropna()
    if day.empty:
        return {"选股日数": 0}
    hits = (use & (f > base.to_numpy()[:, None])).sum()
    matched = pd.Series(mean - bench.to_numpy()).dropna()
    return {"选股日数": len(day), "日均只数": n[n > 0].mean(), "超额(对股票池)": day.mean(),
            "超额(对TOPIX)": matched.mean(), "跑赢比例": hits / n.sum(),
            "约独立样本": len(day) / h, "t值": newey_west_t(day, h)}


def _window(a: Analysis, h: int, start=None, end=None) -> pd.DatetimeIndex:
    # 先限定可见行情，再保留 t+1+h 仍位于区间内的信号日。
    cal = a.data.calendar[WARMUP:]
    if start is not None:
        cal = cal[cal >= pd.Timestamp(start)]
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end)]
    return cal[:-(h + 1)]


class Validator:
    def __init__(self, a: Analysis, h: int, start=None, end=None, shortlist_mask=None):
        self.a, self.h = a, h
        fwd, bench = forward_returns(a, h)
        self.shortlist_mask = shortlist_mask
        idx = _window(a, h, start, end)
        if not len(idx):
            raise ValueError("验证区间不足（前 220 个交易日用于指标预热）")
        self.idx = idx
        self.liquid = a.screen.layers["liquid"].loc[idx]
        self.fwd = fwd.loc[idx].where(self.liquid)
        self.base, self.bench = self.fwd.mean(axis=1), bench.loc[idx]
        rated, has = (a.fundamentals.state.loc[idx] != UNKNOWN) & self.fwd.notna(), self.fwd.notna()
        self.rated = rated
        self.fund_days = idx[(rated.sum(axis=1) >= MIN_COVERAGE * has.sum(axis=1)) & has.any(axis=1)]

    def _row(self, mask: pd.DataFrame, days: pd.Index | None = None, base: pd.Series | None = None) -> dict:
        d = self.idx if days is None else days
        base = self.base if base is None else base
        return _evaluate(mask.loc[d] & self.liquid.loc[d], self.fwd.loc[d], base.loc[d], self.bench.loc[d], self.h)

    def funnel(self) -> pd.DataFrame:
        """逐层叠加：每多一层过滤，超额是否提高。"""
        s = self.a.screen
        cum = s.layers["liquid"]
        rows = {"流动性（基准池）": self._row(cum)}
        for k in ("stage_ok", "sector_ok", "rs_ok"):
            cum = cum & s.layers[k]
            rows[f"＋{LAYER_NAMES[k]}"] = self._row(cum)
        rows["＋买点"] = self._row(cum & s.trigger)
        best = self.shortlist_mask if self.shortlist_mask is not None else historical_shortlist(self.a)
        rows["日报精选（含观察）"] = self._row(best)
        passed = best & s.trigger & self.a.market_block.eq("").to_numpy()[:, None]
        rows["精选且通过开仓初筛"] = self._row(passed)
        good = (self.a.regime.score >= 55).reindex(cum.index).to_numpy()[:, None]
        rows["股票池且大势≥55"] = self._row(cum & good)
        rows["股票池且大势<55"] = self._row(cum & ~good)
        for k in (IMPROVING, NEUTRAL, WEAKENING):
            rows[f"股票池且基本面{k}"] = self._row(cum & (self.a.fundamentals.state == k), self.fund_days)
        rows["提前启动"] = self._row(s.early)
        rows["悄悄上涨"] = self._row(s.quiet_riser)
        return pd.DataFrame(rows).T

    def by_fundamental(self) -> pd.DataFrame:
        """不看趋势，单独检验基本面。基准为同日有评级股票的平均；末行为首尾两组之差。"""
        st, d = self.a.fundamentals.state.loc[self.idx], self.fund_days
        base = self.fwd.where(self.rated).mean(axis=1)
        rows = {k: self._row(st == k, d, base) for k in (IMPROVING, NEUTRAL, WEAKENING)}
        gap = (self.fwd.where(st == IMPROVING).mean(axis=1) - self.fwd.where(st == WEAKENING).mean(axis=1))
        gap = gap.loc[d].dropna()
        rows["改善减走弱"] = {"选股日数": len(gap)} | ({"超额(对股票池)": gap.mean(), "约独立样本": len(gap) / self.h,
                                                "t值": newey_west_t(gap, self.h)} if len(gap) else {})
        return pd.DataFrame(rows).T

    def leave_one_out(self) -> pd.DataFrame:
        """去掉某一层后若超额不降，说明这一层没有证明自己的价值。"""
        s = self.a.screen
        rows = {"四层齐全": self._row(s.eligible)}
        for k in ("stage_ok", "sector_ok", "rs_ok"):
            m = s.layers["liquid"].copy()
            for j, v in s.layers.items():
                if j != k:
                    m &= v
            rows[f"去掉{LAYER_NAMES[k]}"] = self._row(m)
        return pd.DataFrame(rows).T

    def by_stage(self) -> pd.DataFrame:
        return pd.DataFrame({STAGE_INFO[x][0]: self._row(self.a.trend.stage == x) for x in Stage}).T

    def score_quintiles(self) -> pd.DataFrame:
        """评分分五组：若评分有效，超额应从 Q1 到 Q5 递增。"""
        pct = self.a.screen.score.loc[self.idx].where(self.liquid).rank(axis=1, pct=True)
        full = pct.reindex(self.a.data.calendar)
        return pd.DataFrame({f"Q{q + 1}": self._row((full > q / 5) & (full <= (q + 1) / 5)) for q in range(5)}).T

    def rank_ic(self) -> pd.Series:
        """评分及各构成因子与未来收益的截面秩相关均值。"""
        out = {}
        for k, f in {"总评分": self.a.screen.score, **self.a.screen.parts, "基本面": self.a.fundamentals.score}.items():
            x = f.loc[self.fund_days if k == "基本面" else self.idx]
            y = self.fwd.loc[x.index]
            use = x.notna() & y.notna()
            use = use[use.sum(axis=1) >= MIN_NAMES]
            rx, ry = (z.loc[use.index].where(use).rank(axis=1).to_numpy() for z in (x, y))
            if not len(use):
                out[k] = np.nan
                continue
            rx, ry = (np.nan_to_num(r - np.nanmean(r, axis=1, keepdims=True)) for r in (rx, ry))
            with np.errstate(invalid="ignore", divide="ignore"):
                ic = (rx * ry).sum(axis=1) / np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
            out[k] = pd.Series(ic).mean()
        return pd.Series(out, name="IC")


def score_forward_returns(a: Analysis, h: int = 20, start=None, end=None) -> pd.DataFrame:
    """各大势档位之后的 TOPIX 表现。"""
    _, bench = forward_returns(a, h)
    f = pd.DataFrame({"band": a.regime.band, "fwd": bench}).loc[_window(a, h, start, end)].dropna()
    t = f.groupby("band")["fwd"].agg(天数="count", 平均收益="mean", 上涨概率=lambda x: (x > 0).mean(), 最差="min")
    t["约独立样本"] = (t["天数"] / h).round(1)
    return t.reindex([b.name for b in a.config.regime.bands]).dropna()


def item_diagnostics(a: Analysis, h: int = 20, dup: float = 0.6, start=None, end=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(单项条件成立/不成立后的 TOPIX 收益差, 高度相关的条件对)。后者用于处理「指标重复」。"""
    idx = _window(a, h, start, end)
    items, fwd = a.regime.items.loc[idx], forward_returns(a, h)[1].loc[idx]
    rows = {}
    for k in items:
        on, off = fwd[items[k] == 1].dropna(), fwd[items[k] == 0].dropna()
        if len(on) and len(off):
            rows[LABELS[k][1]] = {"成立天数占比": len(on) / (len(on) + len(off)), "成立后": on.mean(),
                                  "不成立后": off.mean(), "差值": on.mean() - off.mean()}
    corr = items.loc[:, items.nunique() > 1].corr()
    pairs = [(LABELS[x][1], LABELS[y][1], corr.at[x, y]) for i, x in enumerate(corr) for y in corr.columns[i + 1:]
             if corr.at[x, y] >= dup]
    table = pd.DataFrame(rows).T
    return (table.sort_values("差值", ascending=False) if len(table) else table,
            pd.DataFrame(pairs, columns=["条件A", "条件B", "相关系数"]).sort_values("相关系数", ascending=False))
