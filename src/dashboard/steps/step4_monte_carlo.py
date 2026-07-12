"""Step 4: Monte Carlo parameters (or skip straight to results)."""

from __future__ import annotations

import streamlit as st

from dashboard.config import CONFIG

from dashboard.wizard_state import (
    STEP_RESULTS,
    get_state,
    next_step,
    prev_step,
    render_progress,
)


def render() -> None:
    state = get_state()
    render_progress(state.current_step)

    st.markdown(
        "<h1 style='text-align:center;margin-bottom:0'>🎲 Monte Carlo parameters</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center;color:#666;margin-top:0'>"
        "Optionally project your portfolio forward with a Monte Carlo simulation, "
        "or skip straight to the analysis.</p>",
        unsafe_allow_html=True,
    )

    _, col, _ = st.columns([1, 3, 1])
    with col:
        run_mc = st.toggle(
            "Run a Monte Carlo simulation",
            value=state.run_mc,
            help="Project the portfolio forward by simulating many possible return paths.",
        )
        state.run_mc = run_mc

        with st.expander("What does the Monte Carlo do?", expanded=False):
            st.markdown(
                "The simulator draws thousands of possible **future return paths** "
                "for your portfolio, using the historical mean return and covariance "
                "as the assumed distribution. Each path becomes a possible ending balance.\n\n"
                "**Outputs:**\n"
                "- Median and percentile ending balances\n"
                "- Probability of profit\n"
                "- Worst-case scenarios (5th percentile, max drawdown)"
            )

        if run_mc:
            st.markdown("### Parameters")
            c1, c2 = st.columns(2)
            with c1:
                state.account_balance = st.number_input(
                    "Account balance ($)",
                    min_value=CONFIG.monte_carlo["minimum_account_balance"],
                    max_value=CONFIG.monte_carlo["maximum_account_balance"],
                    value=float(state.account_balance),
                    step=CONFIG.monte_carlo["account_balance_step"],
                )
                state.trading_years = st.slider(
                    "Trading years",
                    min_value=CONFIG.monte_carlo["minimum_trading_years"],
                    max_value=CONFIG.monte_carlo["maximum_trading_years"],
                    value=state.trading_years,
                )
            with c2:
                state.simulation_count = st.slider(
                    "Number of simulations",
                    min_value=CONFIG.monte_carlo["minimum_simulation_count"],
                    max_value=CONFIG.monte_carlo["maximum_simulation_count"],
                    value=state.simulation_count,
                    step=CONFIG.monte_carlo["simulation_count_step"],
                )
                state.mc_seed = st.number_input(
                    "Random seed (0 = random)",
                    min_value=0,
                    max_value=CONFIG.monte_carlo["maximum_seed"],
                    value=int(state.mc_seed),
                    step=1,
                )

    st.markdown("---")
    b1, b2, b3 = st.columns([1, 1, 2])
    with b1:
        if st.button("← Back", width='stretch'):
            prev_step()
            st.rerun()
    with b3:
        label = "See results →" if not state.run_mc else "Run analysis & projection →"
        if st.button(label, type="primary", width='stretch'):
            # Jump straight to the results step
            state.current_step = STEP_RESULTS
            st.rerun()


