"""Memory-conscious Monte Carlo simulation for a weighted portfolio."""

from __future__ import annotations

import numpy as np


class MonteCarloSimulation:
    """Simulate a portfolio's daily returns from historical moments.

    A linear combination of multivariate-normal asset returns is itself normal.
    Sampling that portfolio distribution directly avoids allocating a
    ``simulations × days × assets`` tensor while preserving the model's results.
    """

    def __init__(
        self,
        weights: np.ndarray,
        mean_returns: np.ndarray,
        cov_matrix: np.ndarray,
        account_balance: float,
        trading_years: int,
        simulation_count: int,
        trading_days_per_year: int,
        max_total_paths: int,
        seed: int | None = None,
    ) -> None:
        self.weights = np.asarray(weights, dtype=float)
        self.mean_returns = np.asarray(mean_returns, dtype=float)
        self.cov_matrix = np.asarray(cov_matrix, dtype=float)
        self.account_balance = float(account_balance)
        self.trading_years = int(trading_years)
        self.simulation_count = int(simulation_count)
        self.trading_days_per_year = int(trading_days_per_year)
        self.max_total_paths = int(max_total_paths)
        self.seed = seed
        self._validate_inputs()
        self.simulations = self._simulate()
        self._paths: np.ndarray | None = None

    def _validate_inputs(self) -> None:
        asset_count = len(self.weights)
        if asset_count == 0:
            raise ValueError("At least one portfolio weight is required.")
        if self.mean_returns.shape != (asset_count,):
            raise ValueError("mean_returns must have one value per portfolio weight.")
        if self.cov_matrix.shape != (asset_count, asset_count):
            raise ValueError("cov_matrix must be square with one row per weight.")
        if not all(
            np.isfinite(values).all()
            for values in (self.weights, self.mean_returns, self.cov_matrix)
        ):
            raise ValueError("Simulation inputs must contain only finite values.")
        if not np.isclose(self.weights.sum(), 1.0, atol=1e-8):
            raise ValueError("Portfolio weights must sum to one.")
        if self.account_balance <= 0:
            raise ValueError("account_balance must be positive.")
        if min(self.trading_years, self.simulation_count, self.trading_days_per_year) <= 0:
            raise ValueError("Simulation horizon, count, and trading days must be positive.")
        if self.simulation_count * self.total_days > self.max_total_paths:
            raise ValueError(
                "Simulation workload exceeds the configured maximum total path values."
            )

    @property
    def total_days(self) -> int:
        return self.trading_years * self.trading_days_per_year

    def _simulate(self) -> np.ndarray:
        """Generate weighted portfolio returns without materializing asset simulations."""
        portfolio_mean = float(self.weights @ self.mean_returns)
        portfolio_variance = float(self.weights @ self.cov_matrix @ self.weights)
        if portfolio_variance < -np.finfo(float).eps:
            raise ValueError("cov_matrix produces a negative portfolio variance.")
        portfolio_standard_deviation = np.sqrt(max(portfolio_variance, 0.0))
        rng = np.random.default_rng(self.seed)
        return rng.normal(
            loc=portfolio_mean,
            scale=portfolio_standard_deviation,
            size=(self.simulation_count, self.total_days),
        )

    def get_paths(self) -> np.ndarray:
        """Return cached cumulative portfolio-value paths."""
        if self._paths is None:
            self._paths = self.account_balance * np.cumprod(1 + self.simulations, axis=1)
        return self._paths

    def get_final_values(self) -> np.ndarray:
        """Return end-of-horizon value for each simulation."""
        return self.get_paths()[:, -1]

    def calculate_drawdown(self) -> np.ndarray:
        """Return the drawdown curve for every simulated portfolio path."""
        paths = self.get_paths()
        running_highs = np.maximum.accumulate(paths, axis=1)
        return (running_highs - paths) / running_highs

    def summary(self, percentiles: tuple[float, ...]) -> dict[str, float | dict[float, float]]:
        """Summarize final values and maximum drawdowns at configured percentiles."""
        if not percentiles or any(percentile < 0 or percentile > 100 for percentile in percentiles):
            raise ValueError("percentiles must be values from 0 through 100.")
        finals = self.get_final_values()
        max_drawdowns = self.calculate_drawdown().max(axis=1)
        return {
            "mean_final": float(np.mean(finals)),
            "median_final": float(np.median(finals)),
            "std_final": float(np.std(finals)),
            "min_final": float(np.min(finals)),
            "max_final": float(np.max(finals)),
            "percentiles": {value: float(np.percentile(finals, value)) for value in percentiles},
            "max_drawdown_mean": float(np.mean(max_drawdowns)),
            "max_drawdown_median": float(np.median(max_drawdowns)),
            "max_drawdown_worst": float(np.max(max_drawdowns)),
            "prob_profit": float(np.mean(finals > self.account_balance)),
        }
