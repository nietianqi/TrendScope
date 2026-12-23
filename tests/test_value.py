from dataclasses import replace

import pandas as pd
import pytest

from trendscope import value
from trendscope.early import signals
from trendscope.cli import main
from trendscope.data import load_dir, save_dir


def setup_sample(a, monkeypatch):
    data, d = a.data, a.last_date
    symbols = data.symbols[:6]
    target = symbols[0]
    u = data.universe.copy()
    u.loc[symbols, "sector"] = "sample"
    close, high, vol = (getattr(data.stocks, k).copy() for k in ("close", "high", "volume"))
    close[symbols], high[symbols], vol[symbols] = 100., 101., 1000.
    close.at[d, target] = 102.
    eps = pd.DataFrame([(d, s, p, cur, cur) for s, cur in zip(symbols, [12.75, 20, 20, 10, 10, 10])
                        for p in value.PERIODS], columns=["date", "symbol", "period", "current", "d90"])
    data = replace(data, universe=u, stocks=replace(data.stocks, close=close, high=high, volume=vol),
                   estimates=eps)
    ma = a.trend.ma20.copy()
    ma[target] = 100.
    state = a.fundamentals.state.copy()
    state.at[d, target] = "中性"
    layers = {k: v.copy() for k, v in a.screen.layers.items()}
    for k in ("liquid", "sector_ok"):
        layers[k].at[d, target] = True
    b = replace(a, data=data, trend=replace(a.trend, ma20=ma),
                fundamentals=replace(a.fundamentals, state=state),
                screen=replace(a.screen, layers=layers, eligible=a.screen.eligible & False))
    b.market_block.at[d] = ""
    monkeypatch.setattr(value, "signals", lambda *args, **kw: pd.DataFrame({target: [2]}, index=[d]))
    return b


def test_leave_one_out_and_sector_gate(analysis, monkeypatch):
    a = setup_sample(analysis, monkeypatch)
    row = value.screen(a).iloc[0]
    assert row["同行数"] == 5 and row["本年同行PE"] == 10
    assert row["次年折价"] == pytest.approx(.2) and row["观察入选"]
    a.screen.layers["sector_ok"].at[a.last_date, row.name] = False
    assert value.screen(a).iloc[0]["复核"] == "行业未过筛"


@pytest.mark.parametrize("field,num", [("current", -1.), ("current", 11.), ("d90", 14.),
                                       ("date", pd.Timedelta(days=1)), ("date", pd.Timedelta(days=-1))])
def test_both_periods_must_pass_on_review_date(analysis, monkeypatch, field, num):
    a = setup_sample(analysis, monkeypatch)
    a.data.estimates.at[1, field] = a.last_date + num if field == "date" else num
    assert not value.screen(a).iloc[0]["估值和盈利过筛"]


def test_thin_peers_and_no_data(analysis, monkeypatch):
    a = setup_sample(analysis, monkeypatch)
    a.data.estimates.at[3, "current"] = 0
    assert "同行不足" in value.screen(a).iloc[0]["复核"]
    assert not value.screen(replace(a, data=replace(a.data, estimates=pd.DataFrame()))).iloc[0]["观察入选"]


def test_window(analysis):
    pd.testing.assert_frame_equal(signals(analysis, sessions=10), signals(analysis, history=True).tail(10))
    with pytest.raises(ValueError):
        signals(analysis, sessions=0)


def test_value_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["value", "--demo", "--sessions", "1"]) == 0
    assert len(list((tmp_path / "output").glob("demo_value_*_1d.csv"))) == 1


def test_guidance_is_same_day_sensitivity_only(analysis, monkeypatch, tmp_path):
    a = setup_sample(analysis, monkeypatch)
    a = replace(a, data=replace(a.data, synthetic=False))
    path = tmp_path / "guidance.csv"
    s, d = a.data.symbols[0], a.last_date
    path.write_text(f"date,symbol,eps\n{d.date()},{s},8.5\n{(d + pd.Timedelta(days=1)).date()},{s},20\n")
    row = value.screen(a, guidance=path).iloc[0]
    assert row["本年折价"] == pytest.approx(.2)
    assert row["按指引替换本年EPS后折价"] == pytest.approx(-.2)


def test_only_patch_marked_zero_volume_proxy(tmp_path, data):
    proxy = data.topix.copy()
    days = proxy.index[-3:]
    proxy.loc[days[:2], "volume"] = 0.
    issues = pd.DataFrame({"date": days[1:], "issue": "TOPIX(1306) 缺当日行情，沿用前收"})
    save_dir(replace(data, topix=proxy, synthetic=False, issues=issues), tmp_path)
    fixes = pd.DataFrame([[101, 102, 99, 100, 123]] * 3, index=days,
                         columns=["open", "high", "low", "close", "volume"])
    fixes.to_csv(tmp_path / "topix_gaps.csv", index_label="date")
    out = load_dir(tmp_path)
    assert out.topix.volume.loc[days].tolist() == [0, 123, proxy.volume.iloc[-1]]
    assert out.topix.close.loc[days[1]] == 100
