"""Offline integrity checks using deliberately synthetic prices."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from portfolio_analyzer import PortfolioAnalyzer


class TestPortfolio(unittest.TestCase):
    def setUp(self):
        self.model = PortfolioAnalyzer(dict.fromkeys("FEDCBA", "test"))
        self.model.initialize_database()
        self.addCleanup(self.model.conn.close)

    @patch("yfinance.Ticker")
    def test_missing_quotes_abort(self, ticker):
        ticker.return_value.history.return_value = pd.DataFrame()
        with self.assertRaises(RuntimeError):
            self.model.fetch_data()

    @patch("yfinance.Ticker")
    def test_weights_and_column_order(self, ticker):
        rng = np.random.default_rng(11)
        def quotes(**kwargs):
            prices = 100 * np.cumprod(1 + rng.normal(.0004, .012, 252))
            return pd.DataFrame(dict(Open=prices, Close=prices, High=prices,
                                     Low=prices, Volume=100),
                                index=pd.bdate_range("2024-01-01", periods=252))
        ticker.return_value.history.side_effect = quotes
        self.model.fetch_data()
        self.model.load_data()
        self.assertEqual(list(self.model.prices), list("FEDCBA"))
        self.model.calculate_metrics()
        for goal in ("volatility", "sharpe"):
            weights = self.model.optimize_portfolio(goal)["weights"]
            self.assertAlmostEqual(sum(weights), 1)
            self.assertTrue(np.all((weights >= -1e-8) & (weights <= .25000001)))
        self.assertTrue(self.model.generate_efficient_frontier(5))
