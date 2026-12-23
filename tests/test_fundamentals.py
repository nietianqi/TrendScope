from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from trendscope import Analysis
from trendscope.data import load_dir, save_dir
from trendscope.data.financials import merge_statements, parse_timeseries
from trendscope.fundamentals import CHECKS, IMPROVING, UNKNOWN, WEAKENING, compute_fundamentals, statement_checks
from trendscope.picks import pick_table, stock_card

COLS = ["revenue", "op_income", "net_income", "gross_profit", "op_cf", "inventory", "equity"]


def st(rows, sym="7203", seen="2030-01-01"):
    d = pd.DataFrame([dict(zip(["period_end", "kind", *COLS], r)) for r in rows])
    return d.assign(symbol=sym, period_end=pd.to_datetime(d["period_end"]), first_seen=pd.Timestamp(seen))


FY = [("2023-03-31", "FY", 100, 10, 7, 30, 12, 20, 70), ("2024-03-31", "FY", 105, 11, 8, 32, 13, 20, 75),
      ("2025-03-31", "FY", 120, 14, 11, 40, 15, 20, 80)]


def test_annual_checks():
    t = statement_checks(st(FY)).iloc[-1][list(CHECKS)]
    assert (t == 1).all()                                       # 增速 5%→14%，毛利率、ROE、现金流都升，库存占比降
    first = statement_checks(st(FY)).iloc[0][list(CHECKS)]
    assert first.isna().all()                                   # 没有上年同期 → 未知，不是「否」


def test_loss_narrowing_counts_as_improvement():
    rows = [("2023-03-31", "FY", 100, -5, -5, 30, 1, 20, 70), ("2024-03-31", "FY", 100, -10, -10, 30, 1, 20, 70),
            ("2025-03-31", "FY", 100, -4, -4, 30, 1, 20, 70)]
    t = statement_checks(st(rows)).iloc[-1]
    assert t["op_accel"] == 1 and t["ni_accel"] == 1


def test_quarter_compares_yoy_not_qoq_and_with_last_annual_growth():
    q = [("2024-06-30", "Q", 20, 2, 1, 6, None, 20, 80), ("2025-03-31", "Q", 90, 9, 6, 45, None, 5, 80),
         ("2025-06-30", "Q", 22, 2, 1, 7, None, 20, 80)]
    t = statement_checks(st(FY + q)).iloc[-1]
    assert t["revenue_accel"] == 0                              # 同比 +10% < 上年度 +14.3%；若误用环比会是 -76%
    assert t["gross_margin_up"] == 1                            # 30% → 31.8%；若误与上季 50% 比则为 0


def test_fiscal_year_change_gives_unknown():
    rows = [FY[0], FY[1], ("2024-12-31", "FY", 80, 9, 6, 25, 9, 20, 80)]     # 改为 12 月决算
    assert statement_checks(st(rows)).iloc[-1][list(CHECKS)].isna().all()


def test_effective_date(data, cfg):
    end = pd.Timestamp("2025-03-31")
    run = lambda **k: compute_fundamentals(replace(data, statements=st(FY, **k)), cfg.fundamental)
    assert run().score["7203"].isna().all()  # 首次抓取在未来，严格模式不可用
    cfg = cfg.override({"fundamental": {"availability": "estimated"}})
    s = run().checks["revenue_accel"]["7203"]
    eff = end + pd.Timedelta(days=60)
    before, after = s[(s.index < eff)], s[s.index >= eff]
    assert before.isna().all() and after.iloc[0] == 1
    assert np.isnan(s.loc[end + pd.Timedelta(days=60 + 400 + 5):].iloc[0])       # 超过 400 天视为过期
    seen = run(seen="2025-05-09").checks["revenue_accel"]["7203"]
    assert seen.loc["2025-05-09"] == 1                          # 已经抓到就说明已公布，不必等满 60 天


def test_companies_do_not_mix():
    two = pd.concat([st(FY, "1111"), st([FY[0], ("2024-03-31", "FY", 50, 1, 1, 5, 1, 40, 70)], "2222")])
    t = statement_checks(two)
    assert len(t) == 5 and (t[t.symbol == "1111"].iloc[-1][list(CHECKS)] == 1).all()
    assert (t[t.symbol == "2222"].iloc[-1][["gross_margin_up", "roe_up", "op_cf_up", "inventory_down"]] == 0).all()


def test_revision_overrides(data, cfg):
    e = pd.DataFrame({"date": data.calendar[-1], "symbol": ["7203"], "period": "0y", "current": [90.0],
                      "d30": [95.0], "d90": [100.0]})
    f = compute_fundamentals(replace(data, statements=st(FY, seen="2025-05-09"), estimates=e), cfg.fundamental)
    d = data.calendar[-1]
    assert f.revision.at[d, "7203"] == pytest.approx(-0.1)
    assert f.state.at[d, "7203"] != IMPROVING                   # 财报好但预期被下调，不算改善
    assert f.state.at[d, "6758"] == UNKNOWN and np.isnan(f.revision.iloc[-2]["7203"])


def test_unreliable_revision_ignored(data, cfg):
    e = pd.DataFrame({"date": data.calendar[-1], "symbol": ["7203", "6758"], "period": "0y", "current": [50.0, 20.0],
                      "d30": [100.0, 1.0], "d90": [100.0, 1.0]})
    f = compute_fundamentals(replace(data, estimates=e), cfg.fundamental)
    assert f.revision.iloc[-1][["7203", "6758"]].isna().all()


def test_parse_and_merge():
    item = lambda n, v, cur="JPY": {"meta": {"type": [n]}, n: [None, {"asOfDate": "2026-03-31", "currencyCode": cur,
                                                                     "reportedValue": {"raw": v}}]}
    p = {"timeseries": {"result": [item("annualOperatingRevenue", 10), item("quarterlyOperatingIncome", 3),
                                   item("annualGrossProfit", 5, "USD"), {"meta": {"type": ["annualInventory"]}}]}}
    rows = parse_timeseries("1", p)
    assert {(r["kind"], r.get("revenue"), r.get("op_income")) for r in rows} == {("FY", 10, None), ("Q", None, 3)}
    old, new = st([FY[0]], seen="2024-01-01"), st([("2023-03-31", "FY", 999, *FY[0][3:]), FY[1]], seen="2025-01-01")
    old["op_cf"] = np.nan
    m = merge_statements(old, new)
    assert len(m) == 2 and m["revenue"].iloc[0] == 100 and m["op_cf"].iloc[0] == 12     # 不被重述覆盖，但补空缺
    assert m["first_seen"].iloc[0] == pd.Timestamp("2024-01-01")


def test_pick_order_and_card(analysis):
    s = analysis.screen
    d = next(x for x in analysis.data.calendar[::-1] if s.eligible.loc[x].sum() >= 8)
    t = pick_table(analysis, d)
    order = {IMPROVING: 0, WEAKENING: 2}
    for _, g in t.groupby("层级"):
        assert g["基本面"].map(lambda v: order.get(v, 1)).is_monotonic_increasing
    last = pick_table(analysis)
    good = last[last["共振"]]
    assert (good["基本面"] == IMPROVING).all() and (good["预期修正"] > 0.01).all()
    step = next(x for x in stock_card(analysis, "7203").steps if "基本面" in x.question)
    assert "EPS 预期" in step.detail


def test_financials_folder(data, cfg, tmp_path):
    save_dir(data, tmp_path / "m")
    (tmp_path / "f").mkdir()
    data.statements.to_csv(tmp_path / "f" / "statements.csv", index=False)
    data.estimates.to_csv(tmp_path / "f" / "estimates.csv", index=False)
    x = load_dir(tmp_path / "m", financials=tmp_path / "f")
    a, b = compute_fundamentals(x, cfg.fundamental), compute_fundamentals(data, cfg.fundamental)
    pd.testing.assert_frame_equal(a.score, b.score, check_freq=False, check_names=False)
    assert Analysis.run(replace(data, statements=pd.DataFrame(), estimates=pd.DataFrame())).fundamentals.score.isna().all().all()
