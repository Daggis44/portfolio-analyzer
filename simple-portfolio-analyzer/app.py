import datetime as dt
from typing import List

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

from simple_portfolio.metrics import (
    compute_returns,
    metrics_table,
    normalize_to_100,
)


st.set_page_config(page_title="Simple Portfolio Analyzer", layout="wide")


@st.cache_data(show_spinner=False)
def fetch_prices(tickers: List[str], start: dt.date, end: dt.date) -> pd.DataFrame:
    """
    Download adjusted close prices for given tickers and date range.
    """
    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    # yfinance returns different shapes depending on #tickers; normalize to a clean 2D frame
    if isinstance(data.columns, pd.MultiIndex):
        closes = {}
        for t in tickers:
            try:
                closes[t] = data[t]["Close"]
            except Exception:
                pass
        df = pd.DataFrame(closes)
    else:
        # Single ticker case
        if "Close" in data.columns:
            df = data["Close"].to_frame(name=tickers[0])
        else:
            df = data.to_frame(name=tickers[0])

    # Drop columns that are entirely NaN (invalid tickers)
    df = df.dropna(axis=1, how="all")
    # Forward fill minor gaps
    df = df.ffill().dropna(how="any")
    return df


def resample_prices(df: pd.DataFrame, freq_label: str) -> pd.DataFrame:
    """
    Resample to user-selected frequency.
    """
    if freq_label == "Daily":
        return df
    elif freq_label == "Weekly":
        return df.resample("W-FRI").last()
    elif freq_label == "Monthly":
        return df.resample("M").last()
    else:
        return df


def main():
    st.title("📈 Simple Portfolio Analyzer")
    st.markdown(
        "Quickly explore assets, compare performance, and compute core risk/return metrics."
    )

    with st.sidebar:
        st.header("Settings")
        default_tickers = "AAPL, MSFT, NVDA, EQNR.OL, DNB.OL"
        tickers_str = st.text_input("Tickers (comma-separated)", value=default_tickers)
        tickers = [t.strip() for t in tickers_str.split(",") if t.strip()]

        today = dt.date.today()
        default_start = today - dt.timedelta(days=365)
        start_date = st.date_input("Start date", value=default_start)
        end_date = st.date_input("End date", value=today, min_value=start_date)

        freq_label = st.selectbox("Frequency", ["Daily", "Weekly", "Monthly"], index=0)

        risk_free = st.number_input("Risk-free rate (annual, e.g., 0.03 = 3%)", value=0.03, step=0.005, format="%.3f")
        use_log = st.checkbox("Use log returns", value=False)
        roll_win = st.number_input("Rolling volatility window (periods)", value=21, min_value=5, max_value=252, step=1)

        st.caption("Tip: For Oslo Børs tickers, append `.OL` (e.g., `EQNR.OL`, `DNB.OL`).")

    if not tickers:
        st.warning("Please enter at least one ticker.")
        st.stop()

    with st.spinner("Downloading prices..."):
        prices_daily = fetch_prices(tickers, start_date, end_date)

    if prices_daily.empty:
        st.error("No valid price data retrieved. Check your tickers or date range.")
        st.stop()

    # Resample
    prices = resample_prices(prices_daily, freq_label)

    # Metrics
    freq_code = {"Daily": "D", "Weekly": "W", "Monthly": "M"}[freq_label]
    rets = compute_returns(prices, log=use_log).dropna(how="all")
    table = metrics_table(prices, freq_code=freq_code, risk_free_rate=risk_free, log_returns=use_log)
    st.subheader("Metrics")
    st.dataframe(table.round(4))

    # Normalized price plot
    st.subheader("Normalized Prices (start = 100)")
    norm = normalize_to_100(prices)
    fig1, ax1 = plt.subplots()
    norm.plot(ax=ax1)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Index (100 = start)")
    ax1.grid(True, linewidth=0.3)
    st.pyplot(fig1, clear_figure=True)

    # Cumulative return plot
    st.subheader("Cumulative Returns")
    cumulative = (1 + rets).cumprod() - 1.0
    fig2, ax2 = plt.subplots()
    cumulative.plot(ax=ax2)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Cumulative Return")
    ax2.grid(True, linewidth=0.3)
    st.pyplot(fig2, clear_figure=True)

    # Rolling volatility (computed on the selected frequency)
    st.subheader(f"Rolling Volatility ({roll_win} periods)")
    ann_map = {"D":252, "W":52, "M":12}
    roll_vol = rets.rolling(int(roll_win)).std() * np.sqrt(ann_map[freq_code])
    fig3, ax3 = plt.subplots()
    roll_vol.plot(ax=ax3)
    ax3.set_xlabel("Date")
    ax3.set_ylabel("Annualized Volatility")
    ax3.grid(True, linewidth=0.3)
    st.pyplot(fig3, clear_figure=True)

    st.caption(
        "Data via yfinance. This tool is for educational purposes only and not financial advice."
    )


if __name__ == "__main__":
    main()
