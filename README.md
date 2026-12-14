# Portfolio risk optimization

How do minimum volatility and maximum Sharpe allocations differ when each stock is capped at 25%? This Python exercise compares long-only portfolios across 16 equities.

**Data correction.** The previous database lacked verifiable price provenance. I withdrew the performance figures and charts based on it. This version publishes no return estimates.

## Run the analysis

```bash
python -m pip install -r requirements.txt
python portfolio_analyzer.py
```

The script requests three years of adjusted daily prices from Yahoo Finance through yfinance. It uses an in-memory SQLite database and stops if a ticker fails or the price panel is incomplete. The observation window moves with the run date.

## Interpretation

The optimizer annualizes daily arithmetic means and sample covariances using 252 trading days. It assumes a 4.5% annual risk-free rate. The efficient frontier uses the same sample to select and evaluate weights. Results are sensitive to the chosen stocks and period. The model omits transaction costs and taxes.

Before publishing results, record the observation dates and data source, independently verify the prices and evaluate the fixed weights on a later sample.
