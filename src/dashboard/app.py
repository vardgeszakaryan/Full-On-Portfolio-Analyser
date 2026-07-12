"""Streamlit entry point for the portfolio dashboard.

A 4-step wizard:
    1. Select your stocks (search-first, full-screen)
    2. Pick a date range
    3. Allocation scheme & risk-free rate
    4. (Optional) Monte Carlo parameters
    → Results dashboard

Run with:
    uv run streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import os
import sys

# Make the `src` package importable regardless of how the app is launched.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_THIS_DIR)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import streamlit as st

from dashboard.config import CONFIG
from dashboard.steps.step1_tickers import render as render_tickers
from dashboard.steps.step2_dates import render as render_dates
from dashboard.steps.step3_weights import render as render_weights
from dashboard.steps.step4_monte_carlo import render as render_monte_carlo
from dashboard.steps.step5_results import render as render_results
from dashboard.wizard_state import (
    STEP_DATES,
    STEP_MONTE_CARLO,
    STEP_RESULTS,
    STEP_TICKERS,
    STEP_WEIGHTS,
    get_state,
)

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title=CONFIG.application["page_title"],
    page_icon=CONFIG.application["page_icon"],
    layout=CONFIG.application["layout"],
    initial_sidebar_state=CONFIG.application["initial_sidebar_state"],
)

# Hide the default Streamlit sidebar/menu chrome for a clean, focused UI.
st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {display: none;}
        [data-testid="stToolbar"] {display: none;}
        .block-container {max-width: 1200px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def main() -> None:
    state = get_state()
    step = state.current_step

    if step == STEP_TICKERS:
        render_tickers()
    elif step == STEP_DATES:
        render_dates()
    elif step == STEP_WEIGHTS:
        render_weights()
    elif step == STEP_MONTE_CARLO:
        render_monte_carlo()
    elif step == STEP_RESULTS:
        render_results()
    else:
        # Should never happen, but recover gracefully.
        state.current_step = STEP_TICKERS
        st.rerun()


main()
