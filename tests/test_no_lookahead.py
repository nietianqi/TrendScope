"""最重要的测试：用截断到 t 日的数据重算，t 日的全部结论必须与使用完整数据时相同。"""
import pandas as pd
import pytest

from trendscope import Analysis


@pytest.mark.parametrize("pos", [330, 455, 583])
def test_truncation_invariance(data, cfg, analysis, pos):
    d = data.calendar[pos]
    cut = Analysis.run(data.truncate(d), cfg)
    assert cut.last_date == d
    for view in ("regime", "sectors", "trend", "screen", "fundamentals"):
        full, part = getattr(analysis, view), getattr(cut, view)
        for name in full.__dataclass_fields__:
            x, y = getattr(full, name), getattr(part, name)
            pairs = [(f"{name}.{k}", x[k], y[k]) for k in x] if isinstance(x, dict) else [(name, x, y)]
            for label, u, v in pairs:
                if isinstance(u, pd.DataFrame):
                    pd.testing.assert_series_equal(u.loc[d], v.loc[d], obj=f"{view}.{label}")
                elif isinstance(u, pd.Series):
                    assert u.at[d] == v.at[d] or (pd.isna(u.at[d]) and pd.isna(v.at[d])), f"{view}.{label}"
