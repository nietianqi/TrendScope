import pandas as pd
import pytest

from trendscope.data import context, load_dir, save_dir


def test_feed_pagination_initial_values_and_manual_priority(tmp_path, monkeypatch, data):
    monkeypatch.setenv("FRED_API_KEY", "demo")
    monkeypatch.setenv("JQUANTS_API_KEY", "demo")

    def fake(url, params, headers):
        if "fred" in url:
            assert params["output_type"] == 4
            return {"observations": [
                {"date": "2026-09-01", "realtime_start": "2026-10-01", "value": "98"},
                {"date": "2026-10-01", "realtime_start": "2026-11-01", "value": "99"}]}
        if "margin" in url:
            return {"data": [{"Code": "72030", "LongVol": 500, "ShrtVol": 200,
                              "PubDate": "2026-10-12", "Date": "2026-10-09"}]}
        row = {"Section": "TSEPrime", "PubDate": "2026-10-08", "FrgnBal": 50,
               "StDate": "2026-09-28", "EnDate": "2026-10-02"}
        if params.get("pagination_key"):
            return {"data": [dict(row, PubDate="2026-10-10", FrgnBal=100)]}
        return {"data": [row], "pagination_key": "page2"}

    monkeypatch.setattr(context, "_get", fake)
    manual = tmp_path / "manual"
    save_dir(data, tmp_path / "m")
    for name in ("macro", "flows"):
        (tmp_path / "m" / f"{name}.csv").unlink()
    for _ in range(2):
        context.update(manual, "2026-01-01", "2026-12-01", True, "2026-10-12", ["global_growth=DEMO"])
    m = load_dir(tmp_path / "m", manual)
    assert m.flows.at[pd.Timestamp("2026-10-09"), "foreign_net_buy"] == 50000
    assert m.flows.at[pd.Timestamp("2026-10-13"), "margin_short"] == 200
    assert m.macro.global_growth.tolist() == [98, 99]
    (manual / "macro.csv").write_text("date,global_growth\n2026-10-02,1\n")
    assert load_dir(tmp_path / "m", manual).macro.global_growth.dropna().tolist() == [1]


def test_no_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("JQUANTS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="JQUANTS_API_KEY"):
        context.update(tmp_path, "2026-01-01", "2026-01-31", flows=True)
    assert not list(tmp_path.iterdir())


def test_free_check_private_prompt(monkeypatch, capsys, tmp_path):
    from trendscope.cli import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("JQUANTS_API_KEY", raising=False)
    monkeypatch.setattr(context.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(context, "getpass", lambda _: "fake-test-only")

    def fake(url, params, headers):
        assert url == "https://api.jquants.com/v2/equities/master"
        assert headers == {"x-api-key": "fake-test-only"}
        age = pd.Timestamp.now(tz="Asia/Tokyo").date() - pd.Timestamp(params["date"]).date()
        assert 100 <= age.days <= 120
        return {"data": [{"Code": params["code"], "Date": params["date"]}]}

    monkeypatch.setattr(context, "_get", fake)
    assert main(["check-jquants"]) == 0
    captured = capsys.readouterr()
    assert "验证通过" in captured.out and "fake-test-only" not in captured.out + captured.err
    assert "JQUANTS_API_KEY" not in context.os.environ
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("message,expected", [
    ("The incoming api key is invalid or expired.", "密钥无效或已过期"),
    ("Forbidden", "外资数据至少需要 Light"),
    (None, "域名解析失败"),
])
def test_jquants_access_errors(monkeypatch, message, expected):
    import io

    class Fake:
        def open(self, request, timeout):
            if message is None:
                raise context.URLError(context.socket.gaierror())
            body = io.BytesIO((message + " private-test-value").encode())
            raise context.HTTPError(request.full_url, 403, "Forbidden", {}, body)

    monkeypatch.setattr(context, "build_opener", lambda *_: Fake())
    with pytest.raises(RuntimeError, match=expected) as exc:
        context._jquants("equities/investor-types", {}, key="private-test-value")
    assert "private-test-value" not in str(exc.value)
