"""文档中给出具体数字的规则，逐条对照。"""
import pandas as pd
import pytest

from trendscope.fundamentals import decompose_price, expectation_gap
from trendscope.indicators import relative_strength
from trendscope.macro import UNKNOWN, classify_cycle
from trendscope.regime import LABELS, band_of, exposure_cap, rally_quality
from trendscope.trend import volume_price


@pytest.mark.parametrize("eps,pe,price,chg,label", [
    (130, 20, 2600, 0.30, "盈利驱动"), (100, 30, 3000, 0.50, "估值驱动"), (130, 30, 3900, 0.95, "戴维斯双击"),
    (130, 12, 1560, -0.22, "盈利增长但估值下降"), (70, 12, 840, -0.58, "戴维斯双杀")])
def test_price_decomposition(eps, pe, price, chg, label):
    d = decompose_price(100, 20, eps, pe)
    assert d.price1 == price and d.total == pytest.approx(chg) and d.label == label


def test_loss_making_company_rejected():
    with pytest.raises(ValueError):
        decompose_price(-10, 20, 5, 20)


def test_expectation_gap():
    assert expectation_gap(0.50, 0.30)[1] == "低于预期"     # 增长 30% 仍可能下跌
    assert expectation_gap(-0.30, -0.10)[1] == "超预期"


@pytest.mark.parametrize("g,i,name", [(1, -1, "复苏期"), (1, 1, "过热期"), (-1, 1, "滞胀期"), (-1, -1, "衰退期")])
def test_cycle(g, i, name):
    assert classify_cycle(g, i).name == name


def test_cycle_unknown():
    assert classify_cycle(float("nan"), 1) is UNKNOWN


def test_weights_match_document(cfg):
    w = cfg.regime.weights
    group = pd.Series(w).groupby({k: v[0] for k, v in LABELS.items()}).sum()
    assert group.to_dict() == {"宏观环境": 15, "海外市场": 15, "日本大盘": 30, "市场广度": 20, "资金情况": 10, "风险情绪": 10}
    assert len(w) == 17


@pytest.mark.parametrize("score,name,cap", [
    (100, "强势上涨", 1.0), (85, "强势上涨", 0.8), (84, "偏强上涨", 0.78), (70, "偏强上涨", 0.5), (55, "震荡偏强", 0.3),
    (54, "震荡偏弱", 0.2867), (40, "震荡偏弱", 0.1), (25, "下降趋势", 0.0), (24, "高风险环境", 0.0), (0, "高风险环境", 0.0)])
def test_bands(cfg, score, name, cap):
    assert band_of(score, cfg.regime).name == name
    assert exposure_cap(score, cfg.regime) == pytest.approx(cap, abs=1e-3)


def test_relative_strength_table():
    idx = pd.bdate_range("2024-01-01", periods=21)
    line = lambda r: [100.0] * 20 + [100 * (1 + r)]
    close = pd.DataFrame({"A": line(.15), "B": line(.08), "C": line(.02), "D": line(-.10)}, index=idx)
    rs = relative_strength(close, pd.Series(line(.05), idx), 20).iloc[-1]
    assert rs.tolist() == pytest.approx([.10, .03, -.03, -.15])


def test_rally_a_vs_b():
    assert "狭窄" in rally_quality(0.020, 0.002, 0.30, 7 / 33, -0.1)
    assert "广泛" in rally_quality(0.008, 0.012, 0.80, 29 / 33, 0.1)


@pytest.mark.parametrize("p,v,kw,text", [
    (.02, 1.5, {}, "放量上涨"), (.02, .5, {}, "缩量上涨"), (-.02, 1.5, {}, "放量下跌"), (-.02, .5, {}, "缩量下跌"),
    (0, 1.5, {}, "放量横盘"), (.02, 1.5, {"breakout": True}, "放量突破"), (0, 3, {"near_high": True}, "高位巨量滞涨"),
    (float("nan"), 1, {}, "数据不足")])
def test_volume_price(p, v, kw, text):
    assert volume_price(p, v, **kw).startswith(text)
