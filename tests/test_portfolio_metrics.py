"""Regression tests for canonical portfolio performance metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analytics.portfolio_metrics import (  # noqa: E402
    calculate_portfolio_metrics,
    calculate_return_metrics,
    calculate_real_return_metrics,
)


class PortfolioMetricsTests(unittest.TestCase):
    def test_sharpe_uses_annual_return_and_annual_volatility(self) -> None:
        trading_days = 252
        annual_return = 0.3010
        annual_volatility = 0.1975
        risk_free_rate = 0.04
        daily_returns = pd.Series(
            [annual_return / trading_days - annual_volatility / np.sqrt(2 * trading_days),
             annual_return / trading_days + annual_volatility / np.sqrt(2 * trading_days)]
        )

        metrics = calculate_return_metrics(daily_returns, risk_free_rate, trading_days)

        expected = (annual_return - risk_free_rate) / annual_volatility
        self.assertAlmostEqual(metrics.sharpe_ratio, expected, places=12)
        self.assertLess(metrics.sharpe_ratio, 2.0)

    def test_portfolio_metrics_reject_non_normalized_weights(self) -> None:
        returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.01, 0.00]})
        with self.assertRaisesRegex(ValueError, "sum to one"):
            calculate_portfolio_metrics(
                returns,
                pd.Series({"A": 0.7, "B": 0.7}),
                0.04,
                252,
            )

    def test_real_metrics_use_compounded_inflation_adjustment(self) -> None:
        returns = pd.Series([0.01, 0.02, -0.01, 0.015])
        nominal = calculate_return_metrics(returns, 0.04, 252)
        real = calculate_real_return_metrics(returns, 0.04, 0.03, 252)

        self.assertLess(real.annualized_return, nominal.annualized_return)
        self.assertTrue(np.isfinite(real.sharpe_ratio))


if __name__ == "__main__":
    unittest.main()

