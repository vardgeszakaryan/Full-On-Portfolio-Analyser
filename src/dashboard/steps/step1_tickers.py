"""Step 1: Big stock-search-first landing page."""

from __future__ import annotations

import streamlit as st

from dashboard.config import CONFIG

from dashboard.components.ticker_search import (
    results_to_dataframe,
    search_companies,
)
from dashboard.wizard_state import get_state, next_step, render_progress


def _add_ticker(symbol: str, name: str, exchange: str) -> None:
    """Append a ticker to the wizard state (deduped, case-insensitive)."""
    state = get_state()
    sym_u = symbol.upper()
    if any(t["symbol"].upper() == sym_u for t in state.selected_tickers):
        return
    state.selected_tickers.append({"symbol": sym_u, "name": name, "exchange": exchange})


def _remove_ticker(symbol: str) -> None:
    state = get_state()
    state.selected_tickers = [
        t for t in state.selected_tickers if t["symbol"].upper() != symbol.upper()
    ]


_CHIP_META = CONFIG.section('ticker_metadata')

def _render_quick_chips() -> None:
    """One-click ticker chips for popular names."""
    st.markdown("**Quick add:**")
    chips = CONFIG.section('quick_add')
    for label, symbols in chips.items():
        st.caption(label)
        cols = st.columns(len(symbols))
        for col, sym in zip(cols, symbols):
            with col:
                if st.button(sym, key=f"chip_{sym}", width='stretch'):
                    name, exch = _CHIP_META.get(sym, (sym, ""))
                    _add_ticker(sym, name, exch)
                    st.rerun()


def render() -> None:
    state = get_state()
    render_progress(state.current_step)

    st.markdown(
        "<h1 style='text-align:center;margin-bottom:0'>📈 Portfolio Dashboard</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center;color:#666;margin-top:0'>"
        "Search for companies or tickers, build your universe, then we'll "
        "handle the analytics.</p>",
        unsafe_allow_html=True,
    )

    # Big, centered search bar
    _, col_m, _ = st.columns([1, 6, 1])
    with col_m:
        query = st.text_input(
            "Search",
            placeholder="🔍  Type a company name or ticker (e.g. 'Apple', 'Tesla', 'NVDA')",
            label_visibility="collapsed",
            key="ticker_search_query",
        )

    st.markdown("---")
    _render_quick_chips()

    # Search results
    if query.strip():
        with st.spinner("Searching Yahoo Finance…"):
            rows = search_companies(query, max_results=CONFIG.data["search_max_results"])
        df = results_to_dataframe(rows)

        if df.empty:
            st.warning(f"No results for **{query}**.")
        else:
            st.markdown("##### Search results")
            for _, row in df.iterrows():
                c1, c2, c3, c4 = st.columns([1.2, 5, 1.6, 1.4])
                c1.markdown(f"**{row['symbol']}**")
                c2.markdown(row["name"])
                c3.caption(f"{row['exchange']} • {row['quote_type']}")
                added = any(
                    t["symbol"].upper() == row["symbol"].upper()
                    for t in state.selected_tickers
                )
                if added:
                    c4.button(
                        "✓ Added",
                        key=f"added_{row['symbol']}",
                        disabled=True,
                        width='stretch',
                    )
                else:
                    if c4.button(
                        "Add",
                        key=f"add_{row['symbol']}",
                        type="primary",
                        width='stretch',
                    ):
                        _add_ticker(row["symbol"], row["name"], row["exchange"])
                        st.rerun()

    # Selected universe
    st.markdown("---")
    st.markdown("### Your selected stocks")
    if not state.selected_tickers:
        st.info(
            "👆 Search above or pick from the quick-add chips to start building "
            "your portfolio. Add the required number of assets to continue."
        )
    else:
        cols_per_row = 3
        rows_count = (len(state.selected_tickers) + cols_per_row - 1) // cols_per_row
        for r in range(rows_count):
            cols = st.columns(cols_per_row)
            for c_idx in range(cols_per_row):
                idx = r * cols_per_row + c_idx
                if idx >= len(state.selected_tickers):
                    break
                t = state.selected_tickers[idx]
                with cols[c_idx]:
                    with st.container(border=True):
                        st.markdown(f"**{t['symbol']}**")
                        st.caption(t.get("name", "") or " ")
                        st.caption(t.get("exchange", "") or " ")
                        if st.button(
                            "Remove",
                            key=f"rm_{t['symbol']}_{idx}",
                            width='stretch',
                        ):
                            _remove_ticker(t["symbol"])
                            st.rerun()

        b1, b2, b3 = st.columns([1, 1, 2])
        with b1:
            if st.button("🗑️ Clear all", width='stretch'):
                state.selected_tickers = []
                st.rerun()
        with b2:
            with st.popover("✏️ Add by symbol", width='stretch'):
                manual = st.text_input(
                    "Comma-separated symbols",
                    placeholder="AAPL, MSFT, GOOGL",
                )
                if st.button("Add", key="manual_add"):
                    for raw in manual.split(","):
                        s = raw.strip().upper()
                        if s:
                            _add_ticker(s, s, "")
                    st.rerun()

    # Navigation
    st.markdown("---")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        can_continue = len(state.selected_tickers) >= CONFIG.application["minimum_assets"]
        if st.button(
            "Next: pick date range →",
            type="primary",
            width='stretch',
            disabled=not can_continue,
        ):
            next_step()
            st.rerun()
        if not can_continue:
            st.caption(f"Add at least {CONFIG.application['minimum_assets']} tickers to continue.")



