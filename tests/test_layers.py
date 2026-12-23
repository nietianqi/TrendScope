import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from trendscope import Analysis
from trendscope.data import Panel
from trendscope.data.market import asof
from trendscope.indicators import pivots
from trendscope.picks import concentration, pick_table, shortlist, stock_card
from trendscope.regime import compute_regime
from trendscope.screener import EARLY, FOCUS, WATCH, effective_bets
from trendscope.trend import DOWN, UP, Stage, compute_trend


def panel(close, cal, volume=1e6):
    c = pd.DataFrame({"X": np.asarray(close, float)}, index=cal[:len(close)])
    v = pd.DataFrame({"X": np.broadcast_to(np.asarray(volume, float), len(close))}, index=c.index)
    return Panel(c, c * 1.002, c * 0.998, c, v)


# ---------- 配置 ----------
def test_bad_weights_and_typos_rejected(cfg):
    with pytest.raises(ValidationError):
        cfg.override({"regime": {"weights": {"vix_low": 50}}})
    with pytest.raises(ValidationError):
        cfg.override({"screen": {"min_turnovr": 1}})
    assert cfg.override({"screen": {"focus_size": 3}}).screen.focus_size == 3


# ---------- 对齐 ----------
def test_asof_expires():
    cal = pd.bdate_range("2024-01-01", periods=40)
    s = asof(pd.Series([1.0], index=[cal[2]]), cal, 5)
    assert np.isnan(s.iloc[1]) and s.iloc[2] == 1 and s.iloc[5] == 1 and np.isnan(s.iloc[30])


# ---------- 趋势 ----------
def test_pivot_is_confirmed_late():
    x = pd.DataFrame({"X": [1, 2, 3, 4, 9, 4, 3, 2, 1.0, 1, 1]})
    last, _ = pivots(x, 3, "high")
    assert last["X"].iloc[:7].isna().all() and last["X"].iloc[7] == 9


def test_structure_and_stage(cal, cfg):
    t = np.arange(300)
    wave = 0.03 * np.sin(t / 5)
    up = compute_trend(panel(100 * np.exp(0.003 * t + wave), cal), cfg.trend)
    dn = compute_trend(panel(100 * np.exp(-0.003 * t + wave), cal), cfg.trend)
    assert (up.structure["X"].iloc[-60:] == UP).mean() > 0.8
    assert (dn.structure["X"].iloc[-60:] == DOWN).mean() > 0.8
    assert (up.stage["X"].iloc[-60:] == Stage.STRENGTHEN).mean() > 0.6
    assert dn.stage["X"].iloc[-60:].isin([Stage.DOWNTREND, Stage.BREAKDOWN]).all()


def test_volume_breakout_starts_trend(cal, cfg):
    rng = np.random.default_rng(0)
    close = np.r_[100 + rng.normal(0, 0.5, 250), np.linspace(104, 107, 8)]
    vol = np.r_[np.full(250, 1e6), np.full(8, 3e6)]
    v = compute_trend(panel(close, cal, vol), cfg.trend)
    assert v.breakout["X"].iloc[250] and v.stage["X"].iloc[-1] == Stage.START
    quiet = compute_trend(panel(close, cal), cfg.trend)     # 无量突破不算
    assert not quiet.breakout["X"].any()


# ---------- 大势评分 ----------
def test_missing_data_is_unknown_not_false(data, cfg, analysis):
    from dataclasses import replace
    bare = replace(data, macro=pd.DataFrame(), flows=pd.DataFrame(), overseas=pd.DataFrame(), domestic=pd.DataFrame())
    d = data.calendar[-1]
    r = compute_regime(bare, analysis.sectors, cfg)
    assert r.items.loc[d, ["policy_easing", "vix_low", "foreign_net_buying", "sp500_above_ma60"]].isna().all()
    assert r.coverage.at[d] == pytest.approx(0.60)
    assert r.raw.at[d] <= 60 and r.score.at[d] == r.raw.at[d]
    r2 = compute_regime(bare, analysis.sectors, cfg.override({"regime": {"missing": "rescale"}}))
    assert r2.score.at[d] == pytest.approx(r.raw.at[d] / 0.60)


def test_score_equals_sum_of_table(analysis):
    d = analysis.last_date
    assert analysis.regime.table(d)["得分"].sum() == analysis.regime.raw.at[d]


# ---------- 行业 ----------
def test_sector_ranks(analysis):
    d = analysis.last_date
    t = analysis.sectors.table(d)
    assert len(t) == 33 and sorted(t["排名"]) == list(range(1, 34))
    h = analysis.sectors.rank_history(d)
    assert h.shape[1] == 6 and (h["提升"] == h.iloc[:, 0] - h.iloc[:, 4]).all()


# ---------- 选股 ----------
def test_tiers_and_pool(analysis):
    s = analysis.screen
    assert not (s.early & s.eligible).any().any()
    assert ((s.days_in_pool > 0) == s.eligible).all().all()
    assert s.eligible.any().any() and s.trigger.any().any()
    d = next(x for x in analysis.data.calendar[::-1] if s.eligible.loc[x].sum() >= 5)
    t = pick_table(analysis, d)
    order = t["层级"].map({FOCUS: 0, WATCH: 1, EARLY: 2})
    assert order.is_monotonic_increasing
    assert set(t.index[t["层级"] != EARLY]) == set(s.eligible.columns[s.eligible.loc[d]])
    assert (t["失效价"] < t["收盘"]).all()


def test_changes_explain_removal(analysis):
    s, cal = analysis.screen, analysis.data.calendar
    d, p = next((cal[i], cal[i - 1]) for i in range(len(cal) - 1, 300, -1)
                if (s.eligible.iloc[i - 1] & ~s.eligible.iloc[i]).any())
    new, gone = s.changes(d, p)
    assert gone and all(gone.values())          # 每个移出都有理由
    assert not set(new) & set(gone)


def test_shortlist_limits_sector(analysis, data, cfg):
    a = Analysis.run(data, cfg.override({"screen": {"max_per_sector": 1}}))
    for d in data.calendar[300::50]:
        t = shortlist(a, d)
        assert t["行业"].is_unique and len(t) <= cfg.screen.focus_size


def test_card_agrees_with_pool(analysis):
    d = analysis.last_date
    for sym in analysis.data.symbols[::6]:
        ok = stock_card(analysis, sym, d).conclusion.startswith("重点关注")
        s = analysis.screen
        assert ok == bool(s.eligible.at[d, sym] and s.trigger.at[d, sym] and analysis.regime.score.at[d] >= 40)
    with pytest.raises(KeyError):
        stock_card(analysis, "0000", d)


def test_effective_bets():
    rng = np.random.default_rng(1)
    f = rng.normal(size=500)
    same = pd.DataFrame({i: f + 0.05 * rng.normal(size=500) for i in range(6)})
    indep = pd.DataFrame(rng.normal(size=(500, 6)))
    assert effective_bets(same) < 1.1 and effective_bets(indep) > 5.5


def test_theme_concentration(analysis):
    _, themes = concentration(analysis, ["8035", "6857", "5803", "9432"])
    assert themes["AI_CAPEX"] == pytest.approx(0.75)
