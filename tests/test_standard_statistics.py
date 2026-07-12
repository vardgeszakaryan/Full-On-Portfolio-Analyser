"""Regression tests for per-asset portfolio statistics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analytics.standard_statistics import (  # noqa: E402
    annual_mean_return,
    annual_volatility,
    annual_portfolio_volatility,
    expected_annual_return,
    expected_return,
    mean_stock_return,
    portfolio_covariance,
    portfolio_volatility,
    summary_table,
)


class StandardStatisticsTests(unittest.TestCase):
    def setUp(self) -> None:
        # Simple 2-asset returns for deterministic for 10 days
        self.returns = pd.DataFrame(
            {
                "A": np.array([0.01, 0.02, -0.01, 0.015, 0.005, -0.005, 0.02, 0.01, -0.01, 0.015]),
                "B": np.array([0.005, 0.01, -0.005, 0.01, 0.003, -0.002, 0.015, 0.005, -0.008, 0.01]),
            }
        )
        self.weights = np.array([0.6, 0.4])
        self.trading_days = 252

    def test_mean_stock_return(self) -> None:
        mu = mean_stock_return(self.returns)
        self.assertEqual(mu.shape, (2,))
        np.testing.assert_array_almost_equal(mu, self.returns.mean().to_numpy())

    def test_annual_mean_return(self) -> None:
        ann = annual_mean_return(self.returns, self.trading_days)
        expected = self.returns.mean().to_numpy() * self.trading_days
        np.testing.assert_array_almost_equal(ann, expected)

    def test_annual_volatility(self) -> None:
        ann_vol = annual_volatility(self.returns, self.trading_days)
        expected = self.returns.std().to_numpy() * np.sqrt(self.trading_days)
        np.testing.assert_array_almost_equal(ann_vol, expected)

    def test_portfolio_covariance(self) -> None:
        cov = portfolio_covariance(self.returns)
        self.assertEqual(cov.shape, (2, 2))
        np.testing.assert_array_almost_equal(cov.to_numpy(), self.returns.cov().to_numpy())

    def test_expected_return(self) -> None:
        mu = mean_stock_return(self.returns)
        exp = expected_return(self.weights, mu)
        expected = float(self.weights @ mu)
        self.assertAlmostEqual(exp, expected)

    def test_portfolio_volatility(self) -> None:
        cov = portfolio_covariance(self.returns)
        vol = portfolio_volatility(self.weights, cov)
        expected = float(np.sqrt(self.weights @ cov.to_numpy() @ self.weights))
        self.assertAlmostEqual(vol, expected)

    def test_expected_annual_return(self) -> None:
        mu = mean_stock_return(self.returns)
        ann = expected_annual_return(self.weights, mu, self.trading_days)
        expected = float(self.weights @ mu) * self.trading_days
        self.assertAlmostEqual(ann, expected)

    def test_annual_portfolio_volatility(self) -> None:
        cov = portfolio_covariance(self.returns)
        ann_vol = annual_portfolio_volatility(self.weights, cov, self.trading_days)
        periodic_vol = float(np.sqrt(self.weights @ cov.to_numpy() @ self.weights))
        expected = periodic_vol * np.sqrt(self.trading_days)
        self.assertAlmostEqual(ann_vol, expected)

    def test_summary_table_structure(self) -> None:
        df = summary_table(self.returns, self.weights, risk_free_rate=0.04, trading_days=self.trading_days)
        self.assertListEqual(
            list(df.columns),
            ["Weight", "Annualized Return", "Annualized Volatility", "Sharpe Ratio", "Return Contribution"],
        )
        self.assertEqual(len(df), 2)
        # Weights should match
        np.testing.assert_array_almost_equal(df["Weight"].to_numpy(), self.weights)
        # Return contribution = weight * annualized return
        np.testing.assert_array_almost_equal(
            df["Return Contribution"].to_numpy(),
            self.weights * df["Annualized Return"].to_numpy(),
        )
        # Per-asset Sharpe = (ann_return - rf) / ann_vol
        ann_ret = df["Annualized Return"].to_numpy()
        ann_vol = df["Annualized Volatility"].to_numpy()
        expected_sharpe = (ann_ret - 0.04) / ann_vol
        np.testing.assert_array_almost_equal(df["Sharpe Ratio"].to_numpy(), expected_sharpe)


if __name__ == "__main__":
    unittest.main()