"""历史复现、交易许可和风险预算的边界回归。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from trendscope.fundamentals import compute_fundamentals
from trendscope.indicators import rolling_drawdown
from trendscope.picks import historical_shortlist, pick_table, shortlist, stock_card
from trendscope.portfolio import simulate, summarize
from trendscope.regime import compute_regime
from trendscope.risk import Account, Budget, Position, budget, risk_plan
from trendscope.validation import Validator, forward_returns, score_forward_returns, item_diagnostics


def test_window_drawdown():
    x = pd.Series([200.] + [100.] * 118)
    assert rolling_drawdown(x, 60).iloc[-1] == 0
    rng = np.random.default_rng(3)
    p = pd.DataFrame(rng.uniform(1, 10, size=(112, 7)))
    p.iloc[45, 1] = np.nan
    expected = p.rolling(12).apply(lambda r: 1 - (r / r.cummax()).min())
    pd.testing.assert_frame_equal(rolling_drawdown(p, 12), expected)


def test_overseas_runs_only_after_source_day(data, cfg, analysis):
    d = data.calendar[-1]
    us = data.overseas.copy()
    us.loc[d] *= 50
    other = replace(data, overseas=us)
    pd.testing.assert_series_equal(other.aligned("overseas", "vix"), data.aligned("overseas", "vix"))
    pd.testing.assert_frame_equal(compute_regime(other, analysis.sectors, cfg).items, analysis.regime.items)
    assert other.aligned("overseas", "vix").at[d] == us.vix.iloc[-2]


def test_sector_boundary(data, cfg, analysis):
    above = analysis.sectors.above_ma20.copy()
    above.iloc[-2:] = 0
    above.iloc[-2:, :20] = 1
    above.iloc[-1, 20] = 1
    r = compute_regime(data, replace(analysis.sectors, above_ma20=above), cfg)
    assert r.items.sectors_above_ma20.tail(2).tolist() == [0, 1]


def test_eps_weekend_is_not_friday(data, cfg):
    e = data.estimates.assign(date=data.calendar[-1] + pd.Timedelta(days=1))
    f = compute_fundamentals(replace(data, estimates=e), cfg.fundamental)
    assert f.revision.isna().all().all()


def test_holdout_boundary(analysis):
    cal = analysis.data.calendar
    start, end = cal[300], cal[480]
    v = Validator(analysis, 60, start, end)
    assert v.idx[0] == start and v.idx[-1] == cal[419]
    assert v.fwd.iloc[-1].notna().any()
    assert score_forward_returns(analysis, 20, start, end)["天数"].sum() == 160
    assert score_forward_returns(analysis, 20, end, end).empty
    assert all(t.empty for t in item_diagnostics(analysis, start=end, end=end))
    with pytest.raises(ValueError):
        Validator(analysis, 60, cal[420], end)


def test_no_filled_open_for_validation(analysis):
    p = analysis.data.stocks
    op, vol = p.open.copy(), p.volume.copy()
    op.iloc[501, 0] = np.nan
    vol.iloc[506, 1] = 0
    a = replace(analysis, data=replace(analysis.data, stocks=replace(p, open=op, volume=vol)))
    ret, _ = forward_returns(a, 5)
    assert ret.iloc[500, :2].isna().all()


def test_shortlist_mask_and_gate(analysis):
    a = analysis
    mask = historical_shortlist(a)
    for d in a.data.calendar[250::11]:
        assert set(shortlist(a, d).index) == set(mask.columns[mask.loc[d]])
    s = a.screen
    d = (s.eligible & s.trigger).any(axis=1).idxmax()
    sym = (s.eligible & s.trigger).loc[d].idxmax()
    for field, value in [("score", 20), ("coverage", 0.3), ("risk_state", "高风险"), ("cap", 0)]:
        col = getattr(a.regime, field).copy()
        col.at[d] = value
        blocked = replace(a, regime=replace(a.regime, **{field: col}))
        t = pick_table(blocked, d)
        assert t.at[sym, "层级"] == "观察" and t["开仓初筛"].eq("仅观察").all()
        assert stock_card(blocked, sym, d).conclusion.startswith("仅观察")


def test_account_budget_and_lots(analysis):
    a = replace(analysis, config=analysis.config.override({"validate": {"cost_bps": 0}}))
    b = Budget(10_000_000, 1_200_000)
    assert b.size(a, "7203", 2000, 1900, 10_000_000)[0] == 500
    assert b.size(a, "7203", 2000, 1900, 10_000_000)[0] == 0
    assert b.size(a, "6758", 2000, 1900, 10_000_000)[0] == 100
    assert b.size(a, "8035", 2000, 1900, 10_000_000)[0] == 0
    assert b.gross == b.cap and b.risk == 60_000


def test_risk_halts_and_invalid_account(analysis):
    a = analysis
    d = a.last_date
    acct = Account(as_of=d.date(), equity=8e6, peak=1e7, previous=9e6, positions={})
    b = budget(a, d, acct)
    assert "回撤熔断" in b.blocks and "日亏损熔断" in b.blocks
    assert "暂停新增" in risk_plan(a, acct)
    assert b.size(a, "7203", 2000, 1900, 8e6)[0] == 0
    with pytest.raises(ValueError):
        budget(a, a.data.calendar[-2], acct)
    acct.positions["0000"] = Position(shares=100, stop=1200)
    with pytest.raises(ValueError):
        budget(a, d, acct)


def test_simulation_has_no_leverage_and_respects_end(analysis):
    cal = analysis.data.calendar
    curve, trades = simulate(analysis, 1e7, start=cal[250], end=cal[600])
    assert curve["日期"].iloc[-1] == cal[600]
    assert curve["现金"].min() >= 0 and curve["持仓数"].max() <= 5
    assert len(trades) > 0 and trades["日期"].min() > cal[250]
    assert "信号日环境" in summarize(analysis, curve, trades, 20)
    assert (trades["股数"] % 100 == 0).all()
    value = trades["股数"] * trades["成交价"]
    flow = value.where(trades["方向"] == "卖", -value) - .001 * value
    cash = flow.groupby(trades["日期"]).sum().reindex(curve["日期"], fill_value=0).cumsum() + 1e7
    np.testing.assert_allclose(cash, curve["现金"], atol=1e-6)
    np.testing.assert_allclose(curve["净值"], cash.to_numpy() + curve["持仓市值"])
    assert curve["累计成本"].iloc[-1] == pytest.approx((trades["股数"] * trades["成交价"]).sum() * .001)
