# Simple Portfolio Analyzer (Streamlit)

A minimal, beginner-friendly finance analytics app you can run locally or deploy (Streamlit Cloud / Hugging Face Spaces).  
It fetches prices with **yfinance**, computes core metrics (annual return, volatility, Sharpe), and renders clean plots.

## Why this is great for your portfolio
- 💼 **Relevant:** Shows core quant concepts recruiters expect (returns, risk, Sharpe).
- 🧪 **Professional:** Includes tests + GitHub Actions CI.
- 🧰 **Extensible:** Add factors, rolling metrics, or an efficient frontier later.
- 🌍 **Norway-ready:** Works with Oslo tickers (e.g., `EQNR.OL`, `DNB.OL`).

## Quickstart

```bash
# 1) Create & activate a virtual env (optional but recommended)
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)

# 2) Install deps
pip install -r requirements.txt

# 3) Run tests (optional, but looks pro)
pytest -q

# 4) Launch the app
streamlit run app.py
```

## Features
- Ticker input (supports multiple, incl. Oslo: `*.OL`)
- Choose frequency (Daily/Weekly/Monthly)
- Use simple or log returns
- Risk-free rate input (annualized)
- Metrics table + normalized price & cumulative return plots
- Rolling volatility visualization
- Clean, commented code with docstrings

## Example tickers
```
AAPL, MSFT, NVDA, EQNR.OL, DNB.OL, BTC-USD
```

## Project Structure
```
simple-portfolio-analyzer/
├─ app.py                      # Streamlit app
├─ simple_portfolio/
│  ├─ __init__.py
│  └─ metrics.py               # Core analytics (returns, vol, Sharpe, etc.)
├─ tests/
│  └─ test_metrics.py          # Unit tests
├─ .github/workflows/python-ci.yml
├─ .gitignore
├─ requirements.txt
├─ requirements-dev.txt
├─ LICENSE
└─ README.md
```

## Roadmap Ideas (for later PRs)
- 🧮 Efficient frontier + max Sharpe portfolio
- 🧠 ML forecasts (prophet, xgboost) with walk-forward validation
- 📊 Factor exposure (Fama-French) & alpha attribution
- 🌐 Simple REST API or FastAPI backend
- 🚀 Dockerfile + one-click deploy



"# portfolio-analyzer" 
