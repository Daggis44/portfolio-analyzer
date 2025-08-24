import pandas as pd
import numpy as np
from simple_portfolio.metrics import (
    compute_returns,
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    metrics_table,
    normalize_to_100,
)


def test_compute_returns_shapes():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    prices = pd.DataFrame({"AAA": [100, 101, 102, 103, 104]}, index=dates)
    rets = compute_returns(prices, log=False)
    assert rets.shape == prices.shape
    assert pd.isna(rets.iloc[0, 0])


def test_annualized_values_constant_return():
    # 1% per day for 10 days (simple returns)
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    rets = pd.DataFrame({"AAA": [0.01]*10}, index=dates)
    ann_ret = annualized_return(rets, "D")["AAA"]
    ann_vol = annualized_volatility(rets, "D")["AAA"]
    assert ann_ret > 0.0
    assert ann_vol >= 0.0


def test_sharpe_reasonable():
    dates = pd.date_range("2020-01-01", periods=50, freq="D")
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        {"AAA": 100 + rng.normal(0, 1, size=50).cumsum()},
        index=dates
    ).clip(lower=1.0)
    rets = compute_returns(prices)
    sr = sharpe_ratio(rets, risk_free_rate=0.01, freq_code="D")["AAA"]
    # Not asserting a fixed value; just ensure it's finite or NaN (no inf)
    assert not np.isinf(sr)


def test_metrics_table():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    prices = pd.DataFrame(
        {
            "AAA": [100, 101, 102, 103, 104],
            "BBB": [50, 49, 50, 50, 51],
        },
        index=dates,
    )
    table = metrics_table(prices, freq_code="D", risk_free_rate=0.0, log_returns=False)
    assert {"annual_return", "annual_vol", "sharpe"}.issubset(set(table.columns))


def test_normalize_to_100():
    dates = pd.date_range("2020-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"AAA": [100, 110, 90]}, index=dates)
    norm = normalize_to_100(prices)
    assert norm.iloc[0, 0] == 100.0
