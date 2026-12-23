from dataclasses import replace
import pandas as pd

from trendscope import Analysis
from trendscope.early import BREAK, WATCH, candidates, evaluate, signals
from trendscope.cli import main


def scenario(a, price=102., high=101., volume_ratio=1.4):
    """构造收盘刚越过 MA20 的单个标的，前 60 天小幅横盘。"""
    sym = a.data.symbols[0]
    idx = a.data.calendar
    p = a.data.stocks
    close, highs = p.close.copy(), p.high.copy()
    close[sym], highs[sym] = 100., high
    close.at[idx[-1], sym] = price
    highs.at[idx[-1], sym] = max(price, high)
    topix = a.data.topix.copy()
    topix["close"] = 100.
    m = a.trend.ma20.copy()
    m[sym] = 100.
    vr = a.trend.volume_ratio.copy()
    vr[sym] = volume_ratio
    mask = a.screen.layers["liquid"].copy()
    mask[:] = False
    mask[sym] = True
    layers = {**a.screen.layers, "liquid": mask}
    return replace(a, data=replace(a.data, stocks=replace(p, close=close, high=highs), topix=topix),
                   trend=replace(a.trend, ma20=m, ma60=m, volume_ratio=vr),
                   screen=replace(a.screen, layers=layers, eligible=mask & False))


def test_breakout_uses_prior_high_and_requires_volume(analysis):
    b = candidates(scenario(analysis))
    assert b.iloc[0]["预警"] == BREAK
    assert b.iloc[0]["前10日高点"] == 101
    assert candidates(scenario(analysis, volume_ratio=1.1)).empty
    assert candidates(scenario(analysis, high=103)).iloc[0]["预警"] == WATCH
    assert candidates(scenario(analysis, price=105)).empty


def test_extended_stock_and_repeats_rejected(analysis):
    a = scenario(analysis)
    sym = a.data.symbols[0]
    a.data.stocks.close.loc[a.data.calendar[-21], sym] = 88
    assert candidates(a).empty
    a.data.stocks.close.loc[a.data.calendar[-21], sym] = 100
    a.data.stocks.close.loc[a.data.calendar[-2], sym] = 101
    assert candidates(a).empty
    assert len(candidates(a, a.data.calendar[-2])) == 1


def test_first_signal_matches_history_and_truncated_data(analysis):
    a = analysis
    full = signals(a, history=True)
    assert full.gt(0).any().any()
    d = full.index[full.gt(0).any(axis=1)][0]
    cut = Analysis.run(a.data.truncate(d), a.config)
    pd.testing.assert_frame_equal(candidates(a, d), candidates(cut))
    pd.testing.assert_series_equal(full.loc[d], signals(cut).iloc[-1])
    pd.testing.assert_frame_equal(evaluate(a, end=a.data.calendar[-30]),
                                  evaluate(Analysis.run(a.data.truncate(a.data.calendar[-30]), a.config)))


def test_early_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["early", "--demo", "--validate"]) == 0
    assert "20 日历史跟踪" in capsys.readouterr().out
    assert len(list((tmp_path / "output").glob("demo_early_*.csv"))) == 1
