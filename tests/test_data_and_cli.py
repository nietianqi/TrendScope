from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from trendscope.cli import main
from trendscope.data import load_dir, load_universe, save_dir
from trendscope.data.jpx import import_jpx
from trendscope.data.quality import clean_stocks, extreme_moves, fill_index, repair_scale, trading_calendar
from trendscope.data.yahoo import drop_partial


def bars(close, idx):
    c = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 100.0})


def test_repair_split_glitch():
    """重现 Yahoo 1306.T 在 2026-03-30/31 的真实错误。"""
    idx = pd.bdate_range("2026-03-26", periods=6)
    df, issues = repair_scale(bars([370, 369, 36.3, 35.9, 376, 378], idx), "T")
    assert df["close"].tolist() == pytest.approx([370, 369, 363, 359, 376, 378])
    assert df["volume"].iloc[2] == pytest.approx(10) and len(issues) == 2


def test_one_way_jump_untouched():
    idx = pd.bdate_range("2026-03-26", periods=8)
    x = bars([100, 100, 50, 51, 50, 52, 51, 50], idx)
    df, issues = repair_scale(x, "T")
    pd.testing.assert_frame_equal(df, x)
    assert not issues


def test_calendar_survives_missing_benchmark():
    idx = pd.bdate_range("2026-12-16", periods=5)
    stocks = pd.DataFrame(100.0, index=idx, columns=list("ABC"))
    stocks.loc[idx[1], ["A", "B"]] = None           # 多数停牌 → 非交易日
    cal = trading_calendar(stocks)
    assert list(cal) == [idx[0], idx[2], idx[3], idx[4]]
    t, issues = fill_index(bars([10, 11, 12, 14], idx[[0, 1, 2, 4]]), cal, "T")
    assert t["close"].tolist() == [10, 12, 12, 14] and [d for d, _ in issues] == [idx[3]]


def test_clean_stocks_three_cases():
    """重现真实案例：8227 漏复权、3676 退市假 K 线、4392 真实暴涨。"""
    idx = pd.bdate_range("2026-02-16", periods=5)
    close = pd.DataFrame({"8227": [10800, 10806, 3635, 3585, 3495], "3676": [1052, 1055, 3.13e9, None, None],
                          "4392": [349, 429, 870, 735, 760], "7203": [100, 101, 102, 101, 100]}, idx, dtype=float)
    vol = pd.DataFrame(100.0, idx, close.columns)
    vol.loc[idx[2], "3676"] = 0
    raw = {**{k: close.copy() for k in ("open", "high", "low", "close")}, "volume": vol}
    splits = {"8227": pd.Series([3.0], [idx[3]]), "3676": pd.Series([3.4e-07], [idx[3]])}
    out, issues = clean_stocks(raw, lambda s: splits.get(s, pd.Series(dtype=float)))
    assert out["close"]["8227"].tolist() == pytest.approx([3600, 3602, 3635, 3585, 3495])
    assert out["volume"]["8227"].tolist() == [300, 300, 100, 100, 100]
    assert out["close"]["3676"].tolist()[:2] == [1052, 1055] and out["close"]["3676"].iloc[2:].isna().all()
    pd.testing.assert_frame_equal(out["close"][["4392", "7203"]], close[["4392", "7203"]])
    assert sum("4392" in t for _, t in issues) == 1
    pd.testing.assert_series_equal(raw["close"]["8227"], close["8227"])      # 不修改输入


def test_extreme_move_flagged():
    idx = pd.bdate_range("2026-01-01", periods=3)
    assert len(extreme_moves(pd.DataFrame({"A": [100, 200, 201.0], "B": [1, 1, 1.0]}, idx))) == 1


@pytest.mark.parametrize("hour,n", [(14, 1), (16, 2)])
def test_partial_bar_dropped(hour, n):
    idx = pd.DatetimeIndex(["2026-12-21", "2026-12-22"])
    now = datetime(2026, 12, 22, hour, tzinfo=ZoneInfo("Asia/Tokyo"))
    assert len(drop_partial(pd.DataFrame({"a": [1, 2]}, idx), "Asia/Tokyo", time(15, 45), now)) == n


def test_builtin_universe():
    u = load_universe()
    assert u["sector"].nunique() == 33 and u.groupby("sector").size().min() >= 2


def test_import_jpx(tmp_path):
    f = tmp_path / "data_j.xlsx"
    pd.DataFrame({
        "日付": ["20261130"] * 5, "コード": ["7203", "8604", "1306", "285A", "9999"],
        "銘柄名": ["トヨタ自動車", "野村HD", "TOPIX ETF", "キオクシア", "ある会社"],
        "市場・商品区分": ["プライム（内国株式）", "プライム（内国株式）", "ETF・ETN", "プライム（内国株式）", "グロース（内国株式）"],
        "33業種区分": ["輸送用機器", "証券、商品先物取引業", "-", "電気機器", "サービス業"]}).to_excel(f, index=False)
    u = import_jpx(f, ["プライム"])
    assert list(u.index) == ["7203", "8604", "285A"]
    assert u.at["8604", "sector"] == "証券・商品先物取引業" and u.at["7203", "themes"] == "AUTO"
    assert len(import_jpx(f, ["プライム", "グロース"])) == 4
    with pytest.raises(ValueError):
        import_jpx(f, ["不存在"])


def test_round_trip_and_manual_override(data, tmp_path):
    small = data.truncate(data.calendar[60])
    save_dir(small, tmp_path / "m")
    (tmp_path / "manual").mkdir()
    (tmp_path / "manual" / "flows.csv").write_text("date,foreign_net_buy\n2024-01-05,123\n")
    (tmp_path / "manual" / "macro.csv").write_text("date,us_policy_rate\n")      # 只有表头 → 用行情目录的
    x = load_dir(tmp_path / "m", tmp_path / "manual")
    assert x.synthetic and x.symbols == small.symbols
    pd.testing.assert_frame_equal(x.stocks.close, small.stocks.close, check_freq=False, check_names=False)
    assert x.flows["foreign_net_buy"].tolist() == [123] and len(x.macro) == len(small.macro)


def test_cli_demo(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for kind in ("daily", "weekly", "monthly"):
        assert main(["pick", "--demo", "--kind", kind]) == 0
        assert "合成数据演示" in capsys.readouterr().out
    csv = next((tmp_path / "output").glob("demo_picks_*.csv"))
    assert csv.read_bytes().startswith(b"\xef\xbb\xbf")
    assert main(["check", "7203", "--demo"]) == 0
    assert main(["sectors", "--demo"]) == 0


def test_cli_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["pick"]) == 1
    assert "fetch" in capsys.readouterr().err
    assert main(["check", "0000", "--demo"]) == 1
