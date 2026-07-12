"""Step 2: Date-range selection."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from dashboard.config import CONFIG

from dashboard.wizard_state import (
    STEP_TICKERS,
    get_state,
    next_step,
    prev_step,
    render_progress,
)


def _parse_date(value, default):
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value:
        try:
            return date.fromisoformat(value)
        except ValueError:
            return default
    return default


def render() -> None:
    state = get_state()
    render_progress(state.current_step)

    st.markdown(
        "<h1 style='text-align:center;margin-bottom:0'>📅 Pick a date range</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center;color:#666;margin-top:0'>"
        "Choose the historical window we'll use to compute returns, volatility, "
        "and the Monte Carlo projection.</p>",
        unsafe_allow_html=True,
    )

    _, col, _ = st.columns([1, 3, 1])
    with col:
        today = date.today()
        # Default: last 3 years
        default_end = _parse_date(state.end_date, today)
        default_start = _parse_date(state.start_date, today - timedelta(days=365 * CONFIG.data["default_history_years"]))

        # Quick presets
        st.markdown("**Quick presets**")
        presets = [(f'{years}Y', timedelta(days=365 * years)) for years in CONFIG.data['date_presets_years']]
        preset_columns = st.columns(len(presets))
        for col_btn, (label, delta) in zip(preset_columns, presets):
            with col_btn:
                if st.button(label, key=f'preset_{label}', width='stretch'):
                    state.end_date = today.isoformat()
                    state.start_date = (today - delta).isoformat()
                    st.rerun()

        st.markdown("**Custom range**")
        c1, c2 = st.columns(2)
        with c1:
            start_date = st.date_input(
                "Start date",
                value=default_start,
                max_value=today,
                key="date_start",
            )
        with c2:
            end_date = st.date_input(
                "End date",
                value=default_end,
                max_value=today,
                key="date_end",
            )

        valid = start_date < end_date
        if not valid:
            st.error("Start date must be before end date.")
        else:
            n_days = (end_date - start_date).days
            st.info(
                f"Selected: **{n_days} days** "
                f"(~{n_days // 365} years, ~{n_days // 7:.0f} weeks)."
            )
            # Persist
            state.start_date = start_date.isoformat()
            state.end_date = end_date.isoformat()

    st.markdown("---")
    b1, b2, b3 = st.columns([1, 1, 2])
    with b1:
        if st.button("← Back", width='stretch'):
            prev_step()
            st.rerun()
    with b3:
        if st.button(
            "Next: allocation & risk →",
            type="primary",
            width='stretch',
            disabled=not valid,
        ):
            next_step()
            st.rerun()


