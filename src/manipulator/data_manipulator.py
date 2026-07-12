from typing import List, Optional

import numpy as np
import pandas as pd


def prices_to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert a price DataFrame into simple periodic returns.

    The first row is dropped because pct_change has no prior price to compare to.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("`prices` must be a pandas DataFrame.")
    if prices.empty:
        raise ValueError("`prices` is empty.")
    return prices.pct_change(fill_method=None).dropna(how="all")


def equal_weights(returns: pd.DataFrame) -> pd.Series:
    """Build an equal-weight allocation (1/N) across the asset columns."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("`returns` must be a pandas DataFrame.")
    n_assets = returns.shape[1]
    if n_assets == 0:
        raise ValueError("`returns` has no columns.")
    weights = pd.Series(1.0 / n_assets, index=returns.columns)
    return weights


def inverse_volatility_weights(returns: pd.DataFrame) -> pd.Series:
    """Build inverse-volatility weights (a.k.a. risk-parity proxy).

    Each weight is proportional to 1/sigma_i. Weights are normalized to sum to 1.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("`returns` must be a pandas DataFrame.")
    if returns.empty:
        raise ValueError("`returns` is empty.")

    volatility = returns.std()
    if (volatility == 0).any():
        zero_cols = volatility[volatility == 0].index.tolist()
        raise ValueError(
            f"Cannot compute inverse-volatility weights: zero volatility for {zero_cols}."
        )
    inv = 1.0 / volatility
    return inv / inv.sum()


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Compute the time series of portfolio returns for given weights."""
    aligned = returns[weights.index]  # preserve column order
    return aligned @ weights


def cumulative_returns(returns: pd.Series) -> pd.Series:
    """Cumulative return curve (growth of $1) for a return series."""
    return (1 + returns).cumprod()


if __name__ == "__main__":
    from ingestor.data_ingestor import DataImporter

    ingestor = DataImporter(
        ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL"],
        start_date="2025-01-01",
    )
    raw = ingestor.import_data()

    # If a single ticker, yfinance returns a flat frame; coerce to a Close-price frame.
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw.xs("Close", axis=1, level=-1)
    else:
        close = raw["Close"].to_frame()

    rets = prices_to_returns(close)
    print("Inverse-volatility weights (%):")
    print((inverse_volatility_weights(rets) * 100).round(2))
    print("\nEqual weights (%):")
    print((equal_weights(rets) * 100).round(2))
