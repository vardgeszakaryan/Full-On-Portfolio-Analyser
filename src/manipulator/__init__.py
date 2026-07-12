"""Manipulator package: returns/weights helpers."""

from manipulator.data_manipulator import (
    cumulative_returns,
    equal_weights,
    inverse_volatility_weights,
    portfolio_returns,
    prices_to_returns,
)

__all__ = [
    "cumulative_returns",
    "equal_weights",
    "inverse_volatility_weights",
    "portfolio_returns",
    "prices_to_returns",
]
