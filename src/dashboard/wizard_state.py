"""Helpers for managing the 4-step wizard state in `st.session_state`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import streamlit as st

from dashboard.config import CONFIG

# Step indices used throughout the wizard.
STEP_TICKERS = 0
STEP_DATES = 1
STEP_WEIGHTS = 2
STEP_MONTE_CARLO = 3
STEP_RESULTS = 4

STEP_TITLES = {
    STEP_TICKERS: "Select your stocks",
    STEP_DATES: "Pick a date range",
    STEP_WEIGHTS: "Allocation & risk",
    STEP_MONTE_CARLO: "Monte Carlo parameters",
    STEP_RESULTS: "Your portfolio analysis",
}


@dataclass
class WizardState:
    """Container for the user's selections across the wizard steps."""

    # Step 1 — tickers
    selected_tickers: List[dict] = field(default_factory=list)
    # Step 2 — dates (kept as ISO strings so the dataclass is hashable-friendly)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    # Step 3 — weights & risk
    weighting: str = CONFIG.allocation["default_method"]
    risk_free_rate: float = CONFIG.allocation["default_risk_free_rate"]
    inflation_rate: float = CONFIG.allocation["default_inflation_rate"]
    # Step 4 — Monte Carlo
    run_mc: bool = CONFIG.monte_carlo["default_enabled"]
    account_balance: float = CONFIG.monte_carlo["default_account_balance"]
    trading_years: int = CONFIG.monte_carlo["default_trading_years"]
    simulation_count: int = CONFIG.monte_carlo["default_simulation_count"]
    mc_seed: int = CONFIG.monte_carlo["default_seed"]
    # Navigation
    current_step: int = STEP_TICKERS


def _ensure_state() -> WizardState:
    """Read (or initialize) the wizard state from `st.session_state`."""
    if "wizard" not in st.session_state:
        st.session_state["wizard"] = WizardState()
    return st.session_state["wizard"]


def get_state() -> WizardState:
    """Public accessor for the wizard state."""
    return _ensure_state()


def reset() -> None:
    """Clear all wizard state and return to step 1."""
    st.session_state["wizard"] = WizardState()
    # Also bust any cached data so the next run re-downloads.
    st.cache_data.clear()


def go_to(step: int) -> None:
    """Move the wizard to a specific step."""
    state = get_state()
    state.current_step = step


def next_step() -> None:
    state = get_state()
    if state.current_step < STEP_RESULTS:
        state.current_step += 1


def prev_step() -> None:
    state = get_state()
    if state.current_step > STEP_TICKERS:
        state.current_step -= 1


def render_progress(current: int) -> None:
    """Render a top-of-page progress bar with step labels."""
    steps = [
        ("1", "Stocks"),
        ("2", "Dates"),
        ("3", "Allocation"),
        ("4", "Monte Carlo"),
        ("5", "Results"),
    ]
    cols = st.columns(len(steps))
    for idx, (col, (num, label)) in enumerate(zip(cols, steps)):
        with col:
            if idx < current:
                st.markdown(
                    f"<div style='text-align:center;color:#4caf50;font-weight:600;'>"
                    f"✓ {label}</div>",
                    unsafe_allow_html=True,
                )
            elif idx == current:
                st.markdown(
                    f"<div style='text-align:center;color:#1f77b4;font-weight:700;"
                    f"border-bottom:3px solid #1f77b4;padding-bottom:4px'>"
                    f"{num}. {label}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div style='text-align:center;color:#9aa0a6;font-weight:500;'>"
                    f"{num}. {label}</div>",
                    unsafe_allow_html=True,
                )
    st.progress(min(current / (len(steps) - 1), 1.0))

