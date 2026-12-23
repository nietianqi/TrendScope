"""读取 JPX 官网「東証上場銘柄一覧」文件，生成带 33 行业分类的股票池。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .market import load_universe

CODE, NAME, MARKET, SECTOR = "コード", "銘柄名", "市場・商品区分", "33業種区分"


def import_jpx(path: str | Path, markets: list[str]) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str)
    else:
        try:
            df = pd.read_excel(path, dtype=str)
        except ImportError as e:
            raise ImportError("读取 .xls 需要 xlrd：pip install xlrd（或用 Excel 另存为 xlsx/csv）") from e
    missing = {CODE, NAME, MARKET, SECTOR} - set(df.columns)
    if missing:
        raise ValueError(f"文件缺少列 {sorted(missing)}，请确认是 JPX 的上市公司一览")
    # 「プライム（内国株式）」等；排除 ETF、REIT、外国株
    m = df[MARKET].fillna("")
    keep = m.str.contains("内国株式") & m.apply(lambda x: any(x.startswith(k) for k in markets))
    df = df[keep & ~df[SECTOR].fillna("-").isin(["-", ""])]
    if df.empty:
        raise ValueError(f"没有符合市场 {markets} 的股票")
    out = pd.DataFrame({"symbol": df[CODE].str.strip().str[:4], "name": df[NAME].str.strip(),
                        "sector": df[SECTOR].str.strip().str.replace("、", "・")}).set_index("symbol")
    out["themes"] = load_universe()["themes"].reindex(out.index)   # 沿用内置的主题标注
    return out[~out.index.duplicated()]
