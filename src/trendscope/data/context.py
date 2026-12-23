"""可选市场数据源。按首次可用日期存储，保持手工文件和历史快照独立。"""
from __future__ import annotations

import json
import os
import socket
import sys
from getpass import getpass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pandas as pd

FIELDS = {"us_policy_rate", "jp_policy_rate", "global_growth", "inflation", "jgb10y"}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        # 不将密钥随重定向转交给其他地址。
        return None


def _get(url, params, headers):
    request = Request(url + "?" + urlencode(params), headers=headers)
    try:
        with build_opener(_NoRedirect).open(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        with exc:
            message = exc.read(4096).decode("utf-8", errors="replace").lower()
        if exc.code == 403 and "incoming api key is invalid or expired" in message:
            raise RuntimeError("J-Quants 密钥无效或已过期（403）") from None
        if exc.code == 403:
            hint = {"equities/investor-types": "外资数据至少需要 Light",
                    "markets/margin-interest": "信用余额至少需要 Standard"}.get(
                        url.rsplit("/v2/", 1)[-1], "请检查套餐、日期范围及访问权限")
            raise RuntimeError(f"访问受限（403），{hint}。无法据此判定密钥无效。") from None
        if exc.code == 429:
            raise RuntimeError("请求频率超限（429），请稍后重试") from None
        raise RuntimeError(f"数据源请求失败（HTTP {exc.code}）") from None
    except URLError as exc:
        reason = "域名解析失败" if isinstance(exc.reason, socket.gaierror) else "网络或 TLS 连接失败"
        raise RuntimeError(f"{reason}，尚未验证密钥") from None
    except (OSError, ValueError) as exc:
        # 避免在报错时输出包含凭据的 URL。
        raise RuntimeError(f"数据源访问失败（{getattr(exc, 'code', type(exc).__name__)}），请检查网络、权限与日期") from None


def _key(name):
    key = os.getenv(name)
    if not key:
        raise ValueError(f"请在本机配置环境变量 {name}")
    return key


def check_jquants():
    """用免费版覆盖的历史上市信息验证连接，不写行情文件或凭据。"""
    key = os.getenv("JQUANTS_API_KEY", "").strip()
    if not key and sys.stdin.isatty():
        key = getpass("输入 J-Quants API Key（隐藏输入，仅本次使用）：").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("请在本机交互终端输入有效密钥或配置 JQUANTS_API_KEY")
    day = (pd.Timestamp.now(tz="Asia/Tokyo") - pd.Timedelta(weeks=16)).date()
    df = _jquants("equities/master", {"date": day.isoformat(), "code": "86970"}, key=key)
    if df.empty or not {"Code", "Date"} <= set(df) or str(df.iloc[0]["Code"]) != "86970":
        raise RuntimeError("未取得预期上市信息，无法确认验证结果")
    return f"J-Quants 上市信息验证通过（86970，{pd.Timestamp(df.iloc[0]['Date']).date()}）。未测试付费接口。"


def _jquants(path, params, *, key=None):
    header = {"x-api-key": key or _key("JQUANTS_API_KEY")}
    rows = []
    while True:
        result = _get("https://api.jquants.com/v2/" + path, params, header)
        if not isinstance(result, dict) or not isinstance(result.get("data"), list):
            raise RuntimeError("J-Quants 返回格式异常")
        rows.extend(result["data"])
        token = result.get("pagination_key")
        if not token:
            return pd.DataFrame(rows)
        if params.get("pagination_key") == token:
            raise ValueError("分页标识重复")
        params["pagination_key"] = token


def foreign(start, end):
    df = _jquants("equities/investor-types", {"section": "TSEPrime", "from": start, "to": end})
    if df.empty:
        raise ValueError("未取得外资数据")
    # 同一统计周有修订时，保留最初公告。金额单位从千日元转换为日元。
    df = df[df.Section == "TSEPrime"].sort_values("PubDate").drop_duplicates(["StDate", "EnDate"])
    df = df.dropna(subset=["FrgnBal", "PubDate"]).copy()
    df["date"] = pd.to_datetime(df.PubDate) + pd.Timedelta(days=1)
    if df.date.duplicated().any():
        raise ValueError("同日包含多个统计周，需人工核对公告")
    return df.set_index("date")[["FrgnBal"]].astype(float).mul(1000).rename(columns={"FrgnBal": "foreign_net_buy"})


def margin(published):
    df = _jquants("markets/margin-interest", {"published_date": published})
    if df.empty:
        raise ValueError("当日没有信用余额公告")
    df = df.dropna(subset=["PubDate", "LongVol", "ShrtVol"]).copy()
    df["date"] = pd.to_datetime(df.PubDate) + pd.Timedelta(days=1)
    if df.duplicated(["date", "Code"]).any() or df.Date.nunique() != 1:
        raise ValueError("存在重复代码或多期信用余额，停止汇总")
    return df.groupby("date")[["LongVol", "ShrtVol"]].sum().rename(
        columns={"LongVol": "margin_long", "ShrtVol": "margin_short"})


def fred(mapping, start, end):
    columns = []
    for spec in mapping:
        field, _, series = spec.partition("=")
        if field not in FIELDS or not series.isalnum():
            raise ValueError("FRED 参数应为 macro.csv 字段名=系列代码")
        payload = _get("https://api.stlouisfed.org/fred/series/observations", {
            "series_id": series, "api_key": _key("FRED_API_KEY"), "file_type": "json",
            "observation_start": start, "realtime_start": "1776-07-04", "realtime_end": end,
            "observation_end": end, "output_type": 4}, {})
        rows = pd.DataFrame(payload["observations"])
        if rows.empty or len(rows) < int(payload.get("count", 0)):
            raise ValueError(f"{series} 无初值或序列超长，请缩短区间")
        rows["value"] = pd.to_numeric(rows.value.replace(".", None), errors="raise")
        rows["available"] = pd.to_datetime(rows.realtime_start) + pd.Timedelta(days=1)
        rows = rows.dropna(subset=["value"]).sort_values(["available", "date"])
        latest = rows[rows.date == rows.date.cummax()].drop_duplicates("available", keep="last")
        columns.append(latest.set_index("available").value.rename(field))
    return pd.concat(columns, axis=1).sort_index()


def update(folder: Path, start: str, end: str, flows=False, published=None, series=None):
    start = pd.Timestamp(start).date().isoformat()
    end = pd.Timestamp(end).date().isoformat()
    if not (flows or published or series):
        raise ValueError("请选择 --flows、--margin-date 或 --fred")
    if pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError("开始日期晚于结束日期")
    tables = {}
    if flows:
        tables["flows"] = foreign(start, end)
    if published:
        tables["margin"] = margin(pd.Timestamp(published).date().isoformat())
    if series:
        tables["macro"] = fred(series, start, end)
    if any(t.empty or t.columns.has_duplicates or t.isna().all().any() for t in tables.values()):
        raise ValueError("更新为空或含重复字段，未保存")
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        dest = folder / f"{name}_feed.csv"
        if dest.exists():
            old = pd.read_csv(dest, index_col="date", parse_dates=True)
            table = old.combine_first(table)
        tmp = dest.with_suffix(".tmp")
        table.sort_index().to_csv(tmp, index_label="date")
        tmp.replace(dest)
    return {k: len(v) for k, v in tables.items()}
