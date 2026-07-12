"""Step 3: Allocation scheme + risk-free-rate explanation."""

from __future__ import annotations

import streamlit as st

from dashboard.config import CONFIG

from dashboard.wizard_state import (
    STEP_MONTE_CARLO,
    get_state,
    next_step,
    prev_step,
    render_progress,
)


def _method_explanation(method: str) -> str:
    if method == "Inverse Volatility":
        return (
            "Each weight is set proportional to **1 / volatility** of that asset. "
            "Stocks with higher volatility get **smaller** weights, calmer stocks get "
            "**larger** weights. The portfolio is normalized so weights sum to 100%."
        )
    if method == "Equal Weight":
        return (
            "Every selected stock gets the same share: **1 / N**. With 8 stocks "
            "each gets 12.5%. Simple, transparent, and a strong baseline benchmark."
        )
    return ""


def render() -> None:
    state = get_state()
    render_progress(state.current_step)

    st.markdown(
        "<h1 style='text-align:center;margin-bottom:0'>⚖️ Allocation & risk</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center;color:#666;margin-top:0'>"
        "Pick how capital is distributed across your selected stocks and set the "
        "risk-free rate used in the Sharpe ratio.</p>",
        unsafe_allow_html=True,
    )

    _, col, _ = st.columns([1, 3, 1])
    with col:
        st.markdown("### Weighting scheme")
        weighting = st.radio(
            "How should the portfolio be allocated?",
            CONFIG.allocation["methods"],
            index=CONFIG.allocation["methods"].index(state.weighting),
            help="Choose how the dashboard distributes capital across your selected stocks.",
        )
        state.weighting = weighting
        st.info(_method_explanation(weighting))

        st.markdown("---")
        st.markdown("### Risk-free rate")
        st.markdown(
            "**What is the risk-free rate?**\n\n"
            "It's the *theoretical* return of an investment with zero risk — typically "
            "modeled as a short-term government bond (e.g. a 3-month US Treasury bill). "
            "Real-world examples right now are around **4–5%**.\n\n"
            "We use it in the **Sharpe ratio**:\n\n"
            "> Sharpe = (Portfolio return − Risk-free rate) / Portfolio volatility\n\n"
            "Subtracting the risk-free rate measures how much **extra** return you earned "
            "per unit of risk, above what you'd get by simply parking cash in a safe bond. "
            "A higher Sharpe = better risk-adjusted performance."
        )

        risk_free_pct = st.slider(
            "Risk-free rate (%)",
            min_value=CONFIG.allocation["rate_min_percent"],
            max_value=CONFIG.allocation["rate_max_percent"],
            value=round(state.risk_free_rate * 100, 2),
            step=CONFIG.allocation["rate_step_percent"],
            help="Annualized. Current short-term US Treasury yields are around 4-5%.",
        )
        state.risk_free_rate = risk_free_pct / 100.0
        st.caption(f"Using **{risk_free_pct:.2f}%** annualized.")

        st.markdown("---")
        st.markdown("### Inflation rate")
        st.markdown(
            "**What is the inflation rate?**\n\n"
            "It's the rate at which the general price level rises — typically measured by CPI. "
            "Current US CPI is around **2–4%**.\n\n"
            "We use it to compute **real returns** (nominal return − inflation), so you can see "
            "the actual purchasing-power growth of your portfolio. All metrics will show both "
            "nominal and real versions."
        )

        inflation_pct = st.slider(
            "Inflation rate (%)",
            min_value=CONFIG.allocation["rate_min_percent"],
            max_value=CONFIG.allocation["rate_max_percent"],
            value=round(state.inflation_rate * 100, 2),
            step=CONFIG.allocation["rate_step_percent"],
            help="Annualized CPI. US CPI is typically 2-4%.",
        )
        state.inflation_rate = inflation_pct / 100.0
        st.caption(f"Using **{inflation_pct:.2f}%** annualized.")

    st.markdown("---")
    b1, _, b3 = st.columns([1, 1, 2])
    with b1:
        if st.button("← Back", width="stretch"):
            prev_step()
            st.rerun()
    with b3:
        if st.button(
            "Next: Monte Carlo parameters →",
            type="primary",
            width="stretch",
        ):
            next_step()
            st.rerun()


