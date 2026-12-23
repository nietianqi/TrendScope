"""P0 市场环境判断：17 项评分 → 仓位上限；另行给出牛/熊/震荡与风险状态。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import macro
from .config import Config, RegimeCfg
from .data import MarketData
from .indicators import flag, ma, realized_vol, ret
from .sector import SectorView

LABELS = {
    "policy_easing": ("宏观环境", "日本及美国货币政策环境改善"),
    "growth_improving": ("宏观环境", "全球经济增长预期改善"),
    "fx_rates_calm": ("宏观环境", "汇率及利率波动可控"),
    "sp500_above_ma60": ("海外市场", "标普500站上60日均线"),
    "nasdaq_above_ma60": ("海外市场", "纳斯达克站上60日均线"),
    "vix_low": ("海外市场", "VIX低于阈值且近期未明显上升"),
    "topix_above_ma200": ("日本大盘", "TOPIX站上200日均线"),
    "topix_above_ma60": ("日本大盘", "TOPIX站上60日均线"),
    "topix_above_ma20": ("日本大盘", "TOPIX站上20日均线"),
    "topix_ma60_rising": ("日本大盘", "TOPIX的60日均线向上"),
    "breadth_ma20": ("市场广度", "超过60%的股票站上20日均线"),
    "new_highs_gt_lows": ("市场广度", "20日新高数量超过新低数量"),
    "sectors_above_ma20": ("市场广度", "超过20/33的行业站上20日均线"),
    "foreign_net_buying": ("资金情况", "海外投资者近4周累计净买入"),
    "up_day_turnover": ("资金情况", "上涨日成交额高于下跌日"),
    "nikkei_vi_low": ("风险情绪", "日经VI低于近期均值"),
    "topix_vol_falling": ("风险情绪", "TOPIX近期波动率下降"),
}
RISK_ITEMS = ["fx_rates_calm", "vix_low", "nikkei_vi_low", "topix_vol_falling"]


@dataclass(frozen=True)
class RegimeView:
    items: pd.DataFrame       # 1/0/NaN
    raw: pd.Series            # 缺失按 0
    coverage: pd.Series       # 可得分值占比
    score: pd.Series          # 按 missing 策略得到、用于决策的分数
    cap: pd.Series            # 现货多头仓位上限
    band: pd.Series
    state: pd.Series          # 牛市/熊市/震荡市
    risk_state: pd.Series     # 正常/升高/高风险
    breadth: pd.DataFrame     # above_ma20, new_highs, new_lows, advancers, decliners
    cfg: RegimeCfg

    def reliable(self, date) -> bool:
        return self.coverage.at[date] >= self.cfg.min_coverage

    def table(self, date) -> pd.DataFrame:
        s = self.items.loc[date]
        w = pd.Series(self.cfg.weights)
        return pd.DataFrame({
            "分类": [LABELS[k][0] for k in s.index], "判断条件": [LABELS[k][1] for k in s.index],
            "结果": s.map({1.0: "✓", 0.0: "✗"}).fillna("缺数据"),
            "得分": (s.fillna(0) * w[s.index]).astype(int), "满分": w[s.index].astype(int)}, index=s.index)

    def flips(self, date, prev) -> pd.DataFrame:
        """两个日期之间发生变化的条件（复盘：与之前判断有什么差异）。"""
        a, b = self.items.loc[prev], self.items.loc[date]
        ch = b[(a != b) & a.notna() & b.notna()]
        return pd.DataFrame({"条件": [LABELS[k][1] for k in ch.index],
                             "变化": ["转好" if v else "转差" for v in ch],
                             "分值": [self.cfg.weights[k] * (1 if v else -1) for k, v in ch.items()]})


def band_of(score: float, cfg: RegimeCfg):
    return next(b for b in cfg.bands if score >= b.min)


def exposure_cap(score: float, cfg: RegimeCfg) -> float:
    """档内线性插值。文档的档位首尾相接，插值后仓位上限随分数连续变化，避免一分之差跳档。"""
    hi = 100.0
    for b in cfg.bands:
        if score >= b.min:
            return b.cap[0] + (b.cap[1] - b.cap[0]) * (min(score, hi) - b.min) / (hi - b.min)
        hi = b.min
    raise ValueError(f"分数越界: {score}")


def compute_regime(data: MarketData, sectors: SectorView, config: Config) -> RegimeView:
    cfg = config.regime
    c = data.topix["close"]
    over = lambda k: data.aligned("overseas", k)
    ma20, ma60, ma200 = ma(c, 20), ma(c, 60), ma(c, 200)
    slope = ma60.diff(config.trend.slope_days)

    close = data.stocks.filled.close
    sma20 = ma(close, 20)
    known = sma20.notna().sum(axis=1)
    above = ((close > sma20).sum(axis=1) / known).where(known > 0)
    r1 = ret(close, 1)
    full = close.rolling(20, min_periods=20)
    breadth = pd.DataFrame({
        "above_ma20": above,
        "new_highs": (close >= full.max()).sum(axis=1).where(known > 0),
        "new_lows": (close <= full.min()).sum(axis=1).where(known > 0),
        "advancers": (r1 > 0).sum(axis=1), "decliners": (r1 < 0).sum(axis=1)})

    def above_ma60(k):
        # 在原生日历上算均线，再对齐，避免日美假期错位污染均线
        if k not in data.overseas:
            return pd.Series(float("nan"), index=data.calendar)
        s = data.overseas_available[k].dropna()
        m = ma(s, 60)
        return _align(flag(s > m, m), data)

    vix, vi = over("vix"), data.aligned("domestic", "nikkei_vi")
    vix_chg = ret(vix, 5)
    fx_vol, rate_chg = realized_vol(over("usdjpy"), 20), over("us10y").diff(20).abs()
    vi_ma, vol20 = ma(vi, 20), realized_vol(c, 20)
    vol_prev = vol20.shift(20)

    turnover, up = data.stocks.turnover.sum(axis=1), c.diff() > 0
    t_up = turnover.where(up).rolling(20, min_periods=5).mean()
    t_dn = turnover.where(c.diff() < 0).rolling(20, min_periods=5).mean()

    if "foreign_net_buy" in data.flows:
        weekly = data.flows["foreign_net_buy"].dropna()
        intervals = weekly.index.to_series().diff().dt.days
        consecutive = intervals.between(3, 11).rolling(3).sum() == 3
        f4 = weekly.rolling(4, min_periods=4).sum().where(consecutive)
        foreign = flag(f4 > 0, f4).reindex(data.calendar, method="ffill", tolerance=pd.Timedelta(days=12))
    else:
        foreign = pd.Series(float("nan"), index=data.calendar)

    sec_ratio = sectors.above_ma20.mean(axis=1, skipna=False)
    items = pd.DataFrame({
        "policy_easing": macro.policy_easing(data),
        "growth_improving": macro.growth_improving(data),
        "fx_rates_calm": flag((fx_vol <= cfg.usdjpy_vol_max) & (rate_chg <= cfg.us10y_change_max), fx_vol, rate_chg),
        "sp500_above_ma60": above_ma60("sp500"),
        "nasdaq_above_ma60": above_ma60("nasdaq"),
        "vix_low": flag((vix < cfg.vix_max) & (vix_chg <= cfg.vix_rise_5d_max), vix, vix_chg),
        "topix_above_ma200": flag(c > ma200, ma200),
        "topix_above_ma60": flag(c > ma60, ma60),
        "topix_above_ma20": flag(c > ma20, ma20),
        "topix_ma60_rising": flag(slope > 0, slope),
        "breadth_ma20": flag(above > cfg.breadth_min, above),
        "new_highs_gt_lows": flag(breadth["new_highs"] > breadth["new_lows"], breadth["new_highs"]),
        "sectors_above_ma20": flag(sec_ratio > cfg.sectors_min_ratio, sec_ratio),
        "foreign_net_buying": foreign,
        "up_day_turnover": flag(t_up > t_dn, t_up, t_dn),
        "nikkei_vi_low": flag(vi < vi_ma, vi_ma),
        "topix_vol_falling": flag(vol20 < vol_prev, vol_prev),
    })
    w = pd.Series(cfg.weights)
    if set(w.index) != set(items.columns):
        raise ValueError(f"权重与评分项不一致: {set(w.index) ^ set(items.columns)}")
    raw = (items.fillna(0) * w).sum(axis=1)
    coverage = (items.notna() * w).sum(axis=1) / 100
    score = raw if cfg.missing == "conservative" else (raw / coverage).where(coverage > 0, 0.0)

    state = pd.Series("震荡市", index=c.index)
    state[(c > ma200) & (ma60 > ma200) & (slope > 0)] = "牛市"
    state[(c < ma200) & (ma60 < ma200) & (slope < 0)] = "熊市"
    state[ma200.isna()] = "未知"
    bad = (items[RISK_ITEMS] == 0).sum(axis=1)
    risk = bad.map(lambda n: "正常" if n <= 1 else "升高" if n == 2 else "高风险")

    risk[items[RISK_ITEMS].isna().any(axis=1) & (bad < 3)] = "未知"

    return RegimeView(items, raw, coverage, score, score.map(lambda s: exposure_cap(s, cfg)),
                      score.map(lambda s: band_of(s, cfg).name), state, risk, breadth, cfg)


def _align(s: pd.Series, data: MarketData, limit: int = 5) -> pd.Series:
    from .data.market import asof
    return asof(s, data.calendar, limit)


def rally_quality(nikkei_ret: float, topix_ret: float, advancer_ratio: float, sector_up_ratio: float,
                  turnover_change: float) -> str:
    """指数涨跌的含金量（文档中行情 A 与行情 B 的区别）。"""
    votes = sum([advancer_ratio >= 0.6, sector_up_ratio >= 0.6, turnover_change > 0,
                 topix_ret >= nikkei_ret - 0.002])
    if max(nikkei_ret, topix_ret) <= 0:
        return "普跌" if advancer_ratio < 0.4 else "指数弱、个股分化"
    return "普涨，基础广泛" if votes >= 3 else "权重股拉动，基础狭窄" if advancer_ratio < 0.5 else "上涨但分化"
