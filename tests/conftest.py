import pandas as pd
import pytest

from trendscope import Analysis, load_config
from trendscope.data.synthetic import make_synthetic


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def data():
    return make_synthetic(days=700)


@pytest.fixture(scope="session")
def analysis(data, cfg):
    return Analysis.run(data, cfg)


@pytest.fixture
def cal():
    return pd.bdate_range("2024-01-01", periods=300)
