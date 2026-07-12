"""Reusable matplotlib/seaborn plot functions for the dashboard."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="darkgrid")


def plot_price_history(prices: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    normalized = prices / prices.iloc[0] * 100
    for col in normalized.columns:
        ax.plot(normalized.index, normalized[col], label=col, linewidth=1.6)
    ax.set_title("Normalized Price History (Start = 100)")
    ax.set_ylabel("Index Level")
    ax.set_xlabel("Date")
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_cumulative_returns(curves: dict[str, pd.Series]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, curve in curves.items():
        ax.plot(curve.index, curve.values, label=label, linewidth=2)
    ax.set_title("Portfolio Cumulative Growth (Start = 1.0)")
    ax.set_ylabel("Growth of $1")
    ax.set_xlabel("Date")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_weights_bar(weights: pd.Series, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    ordered = weights.sort_values(ascending=False)
    colors = sns.color_palette("viridis", n_colors=len(ordered))
    ax.bar(ordered.index, ordered.values * 100, color=colors)
    ax.set_title(title)
    ax.set_ylabel("Weight (%)")
    ax.set_xlabel("Asset")
    ax.tick_params(axis="x", rotation=45)
    for tick, val in zip(ordered.index, ordered.values):
        ax.text(
            tick,
            val * 100 + 0.3,
            f"{val * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


def plot_weights_pie(weights: pd.Series, title: str) -> plt.Figure:
    """Render a pie chart of portfolio weights."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ordered = weights.sort_values(ascending=False)
    colors = sns.color_palette("viridis", n_colors=len(ordered))
    # Only show labels for slices > 2% to avoid clutter
    labels = [idx if val > 0.02 else "" for idx, val in ordered.items()]
    wedges, texts, autotexts = ax.pie(
        ordered.values,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%" if p > 2 else "",
        colors=colors,
        startangle=90,
        textprops={"fontsize": 10},
    )
    ax.set_title(title, fontsize=14, pad=20)
    # Add legend for small slices
    small_slices = [(idx, val) for idx, val in ordered.items() if val <= 0.02]
    if small_slices:
        ax.legend(
            [w for w, (_, v) in zip(wedges, ordered.items()) if v <= 0.02],
            [f"{idx} ({val * 100:.1f}%)" for idx, val in small_slices],
            title="Small holdings",
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            fontsize=8,
        )
    fig.tight_layout()
    return fig


def plot_returns_distribution(returns: pd.Series, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(returns, bins=50, kde=True, ax=ax, color="steelblue", alpha=0.7)
    ax.axvline(
        returns.mean(),
        color="red",
        linestyle="--",
        label=f"Mean = {returns.mean() * 100:.3f}%",
    )
    ax.set_title(title)
    ax.set_xlabel("Daily Return")
    ax.set_ylabel("Frequency")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
        square=True,
        cbar_kws={"shrink": 0.7},
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_drawdown(curve: pd.Series, title: str) -> plt.Figure:
    running_max = curve.cummax()
    drawdown = (curve - running_max) / running_max
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(drawdown.index, drawdown.values, color="crimson", alpha=0.6)
    ax.plot(drawdown.index, drawdown.values, color="darkred", linewidth=1)
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("Date")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_monte_carlo_paths(paths: np.ndarray, account_balance: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    n_sims = min(paths.shape[0], 200)
    sample = paths[:n_sims]
    ax.plot(sample.T, color="steelblue", alpha=0.05)
    p5 = np.percentile(paths, 5, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    ax.plot(p50, color="black", linewidth=2, label="Median")
    ax.plot(p5, color="red", linewidth=1.5, linestyle="--", label="5th percentile")
    ax.plot(p95, color="green", linewidth=1.5, linestyle="--", label="95th percentile")
    ax.axhline(account_balance, color="gray", linestyle=":", label="Initial balance")
    ax.set_title(f"Monte Carlo Portfolio Projection ({paths.shape[0]} simulations)")
    ax.set_ylabel("Portfolio Value ($)")
    ax.set_xlabel("Trading Day")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"${y:,.0f}"))
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_monte_carlo_distribution(
    finals: np.ndarray, account_balance: float
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(finals, bins=60, kde=True, ax=ax, color="seagreen", alpha=0.7)
    ax.axvline(account_balance, color="red", linestyle="--", label="Initial balance")
    ax.axvline(np.median(finals), color="black", linestyle="--", label="Median final")
    ax.set_title("Distribution of Final Portfolio Value")
    ax.set_xlabel("Final Value ($)")
    ax.set_ylabel("Frequency")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend()
    fig.tight_layout()
    return fig
