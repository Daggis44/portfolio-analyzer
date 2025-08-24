from __future__ import annotations

import numpy as np
import pandas as pd


_PERIODS = {"D": 252, "W": 52, "M": 12}


def compute_returns(prices: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    """
    Compute period-over-period returns from a price DataFrame.

    Args:
        prices: DataFrame of prices (index: DatetimeIndex, columns: tickers).
        log: If True, compute log returns; else simple returns.

    Returns:
        DataFrame of returns aligned with prices (first row will be NaN).
    """
    prices = prices.copy()
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices.index must be a DatetimeIndex")

    if log:
        rets = np.log(prices / prices.shift(1))
    else:
        rets = prices.pct_change()

    return rets


def _annualization_factor(freq_code: str) -> int:
    if freq_code not in _PERIODS:
        raise ValueError(f"freq_code must be one of {list(_PERIODS.keys())}")
    return _PERIODS[freq_code]


def annualized_return(returns: pd.DataFrame, freq_code: str = "D") -> pd.Series:
    """
    Annualized return using a geometric approach for simple returns.
    For log returns, a heuristic guards against invalid compounding.
    """
    periods = _annualization_factor(freq_code)

    # If any returns look < -99%, assume they're not simple returns and fallback
    # to a more robust approach using log treatment.
    if returns.min().min() < -0.99:
        ann = (returns.sum(skipna=True) * periods).pipe(np.exp) - 1.0
    else:
        # Geometric annualization
        n = max(len(returns), 1)
        g = (1.0 + returns).prod(skipna=True) ** (periods / n) - 1.0
        ann = g

    return ann


def annualized_volatility(returns: pd.DataFrame, freq_code: str = "D") -> pd.Series:
    """
    Annualized volatility (std * sqrt(periods)).
    """
    periods = _annualization_factor(freq_code)
    return returns.std(skipna=True) * np.sqrt(periods)


def sharpe_ratio(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    freq_code: str = "D",
) -> pd.Series:
    """
    Sharpe ratio using annualized return and volatility.

    Args:
        returns: DataFrame of period returns.
        risk_free_rate: Annual risk-free rate (e.g., 0.03 for 3%).
        freq_code: "D", "W", or "M".

    Returns:
        Series of Sharpe ratios per ticker.
    """
    ann_ret = annualized_return(returns, freq_code=freq_code)
    ann_vol = annualized_volatility(returns, freq_code=freq_code)
    excess = ann_ret - risk_free_rate
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = excess / ann_vol
    return sr.replace([np.inf, -np.inf], np.nan)


def metrics_table(
    prices: pd.DataFrame,
    freq_code: str = "D",
    risk_free_rate: float = 0.0,
    log_returns: bool = False,
) -> pd.DataFrame:
    """
    Compute a tidy table of key metrics for each asset.

    Returns:
        DataFrame with columns: ['annual_return', 'annual_vol', 'sharpe'].
    """
    rets = compute_returns(prices, log=log_returns).dropna(how="all")
    ann_ret = annualized_return(rets, freq_code=freq_code)
    ann_vol = annualized_volatility(rets, freq_code=freq_code)
    sr = sharpe_ratio(rets, risk_free_rate=risk_free_rate, freq_code=freq_code)

    out = pd.DataFrame(
        {
            "annual_return": ann_ret,
            "annual_vol": ann_vol,
            "sharpe": sr,
        }
    ).sort_values("sharpe", ascending=False)
    return out


def normalize_to_100(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize price series to start at 100 for visual comparability.
    """
    first = prices.iloc[0]
    return prices.divide(first).multiply(100.0)
