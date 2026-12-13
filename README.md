# Portfolio risk optimization

**Marcelo Farez · Python, NumPy, SciPy, pandas and SQLite**

How much risk does an investor take when choosing a portfolio from 16 stocks across eight sectors? This study compares two allocation rules using the same historical returns and a 25% limit on each position.

[Portfolio](https://github.com/MarceloF21) · [Analysis code](portfolio_analyzer.py) · [Dependencies](requirements.txt)

## Historical results

| Maximum Sharpe allocation | In-sample estimate |
|---|---:|
| Annualized arithmetic return | 44.00% |
| Annualized volatility | 21.32% |
| Annual risk-free rate assumed | 4.50% |
| Sharpe ratio | 1.853 |

The high return estimate reflects the same period used to choose the weights. It does not measure performance on unseen prices.

## Method

1. Load 12,544 price records from SQLite and calculate daily percentage returns.
2. Estimate annualized mean returns and the covariance matrix.
3. Use SciPy’s SLSQP solver to maximize the Sharpe ratio or minimize volatility. Weights sum to one, short positions are excluded and each holding is capped at 25%.
4. Plot feasible portfolios along the efficient frontier. The original analysis reported 42 optimized points.

## Interpretation

A minimum-volatility portfolio depends on the covariance estimates. Maximizing the Sharpe ratio also depends on the estimated mean returns, which can change materially across sample periods. Beta here uses the equal-weight average of the selected stocks as its market proxy. It should not be read as beta relative to the S&P 500.

## Run the analysis

Use a fresh checkout with the bundled database and a Python virtual environment.

```bash
python -m pip install -r requirements.txt
python portfolio_analyzer.py
```

The script prints risk measures and writes `efficient_frontier.png`. Refreshing prices changes the estimation window. For a stronger test, fit weights on an earlier window and compare them with equal weights on a later, untouched period.
