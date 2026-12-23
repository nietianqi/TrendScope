from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from trendscope.report import build_validation
from trendscope.fundamentals import IMPROVING, UNKNOWN, WEAKENING
from trendscope.validation import Validator, forward_returns, newey_west_t


def test_forward_return_starts_next_open(analysis):
    fwd, bench = forward_returns(analysis, 5)
    o = analysis.data.stocks.filled.open["7203"]
    assert fwd["7203"].iloc[100] == pytest.approx(o.iloc[106] / o.iloc[101] - 1)
    assert fwd.iloc[-6:].isna().all().all()


def test_planted_signal_is_found_and_noise_is_not(analysis):
    v = Validator(analysis, 5)
    full = v.fwd.reindex(analysis.data.calendar)
    cheat = full.rank(axis=1, pct=True) > 0.8                    # 直接偷看未来 → 必须显著为正
    noise = pd.DataFrame(np.random.default_rng(3).random(full.shape) > 0.8, full.index, full.columns)
    good, bad = v._row(cheat), v._row(noise)
    assert good["超额(对股票池)"] > 0.02 and good["t值"] > 10 and good["跑赢比例"] > 0.95
    assert abs(bad["t值"]) < 3 and abs(bad["超额(对股票池)"]) < 0.002


def test_baseline_has_zero_excess(analysis):
    f = Validator(analysis, 20).funnel()
    assert f["超额(对股票池)"].iloc[0] == pytest.approx(0, abs=1e-12)
    assert f["日均只数"].iloc[:5].is_monotonic_decreasing


def test_newey_west_corrects_overlap():
    e = np.random.default_rng(0).normal(0.05, 1, 3000)
    over = pd.Series(e).rolling(20).sum().dropna()
    naive = over.mean() / over.std() * np.sqrt(len(over))
    assert abs(newey_west_t(over, 20)) < abs(naive) / 2.5


def test_report_builds(analysis):
    txt = build_validation(analysis)
    assert "合成数据" in txt and "逐层漏斗" in txt and "IC" in txt


def test_fundamental_test_ignores_sparse_days_and_finds_planted_edge(analysis):
    v = Validator(analysis, 5)
    st = pd.DataFrame(UNKNOWN, analysis.data.calendar, analysis.data.symbols, dtype=object)
    late, early = v.idx[200:], v.idx[:200]
    rank = v.fwd.rank(axis=1, pct=True)
    st.loc[late] = np.where(rank.loc[late] > 0.5, IMPROVING, WEAKENING)
    st.loc[early, analysis.data.symbols[:3]] = WEAKENING          # 早期只覆盖 3 只 → 必须排除
    w = Validator(replace(analysis, fundamentals=replace(analysis.fundamentals, state=st)), 5)
    assert w.fund_days.min() >= late[0]
    t = w.by_fundamental()
    assert t.at["改善减走弱", "t值"] > 10 and t.at[IMPROVING, "超额(对股票池)"] > 0 > t.at[WEAKENING, "超额(对股票池)"]


def test_validation_without_financials(analysis):
    f = analysis.fundamentals
    blank = replace(f, state=pd.DataFrame(UNKNOWN, f.state.index, f.state.columns), score=f.score * np.nan)
    v = Validator(replace(analysis, fundamentals=blank), 20)
    assert (v.by_fundamental()["选股日数"] == 0).all() and np.isnan(v.rank_ic()["基本面"])
    assert np.isfinite(v.rank_ic()["总评分"])
