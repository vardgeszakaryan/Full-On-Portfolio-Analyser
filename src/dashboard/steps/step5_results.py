"""Final step: the actual portfolio analysis & visualizations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.monte_carlo import MonteCarloSimulation
from analytics.portfolio_metrics import calculate_real_return_metrics, calculate_return_metrics
from analytics.standard_statistics import summary_table
from dashboard.config import CONFIG
from dashboard.data_loader import (
    TRADING_DAYS,
    WALK_FORWARD_LOOKBACK,
    apply_inflation_adjustment,
    build_returns,
    compute_real_metrics,
    compute_weights,
    load_benchmark,
    load_lookback_prices,
    load_prices,
    perf_metrics,
    portfolio_curve,
)
from dashboard.plots import (
    plot_correlation_heatmap,
    plot_cumulative_returns,
    plot_drawdown,
    plot_monte_carlo_distribution,
    plot_monte_carlo_paths,
    plot_price_history,
    plot_returns_distribution,
    plot_weights_pie,
)
from dashboard.wizard_state import (
    STEP_MONTE_CARLO,
    STEP_TICKERS,
    get_state,
    render_progress,
    reset,
)

# --- Cached data loaders ---


@st.cache_data(ttl=CONFIG.data["cache_ttl_seconds"], show_spinner="Downloading price data from Yahoo Finance…")
def _load_prices_cached(
    tickers_key: tuple[str, ...], start: str, end: str
) -> pd.DataFrame:
    return load_prices(list(tickers_key), start, end)


@st.cache_data(ttl=CONFIG.data["cache_ttl_seconds"], show_spinner="Downloading benchmark…")
def _load_benchmark_cached(ticker: str, start: str, end: str) -> pd.Series:
    return load_benchmark(ticker, start, end)



@st.cache_data(ttl=CONFIG.data["cache_ttl_seconds"], show_spinner="Loading weight-estimation data…")
def _load_lookback_prices_cached(
    tickers_key: tuple[str, ...], start: str, lookback_days: int
) -> pd.DataFrame:
    return load_lookback_prices(list(tickers_key), start, lookback_days)

@st.cache_data(show_spinner="Computing returns…")
def _returns_cached(prices: pd.DataFrame) -> pd.DataFrame:
    return build_returns(prices)


def _format_pct(v):
    return f"{v:.2%}" if pd.notna(v) else "—"


def _format_pct_signed(v):
    return f"{v:+.2%}" if pd.notna(v) else "—"


def _format_money(v):
    return f"${v:,.0f}"


def _load_data():
    """Load prices, returns, benchmark. Returns (prices, returns, spy_series) or st.stop()."""
    state = get_state()
    tickers = [t["symbol"] for t in state.selected_tickers]

    try:
        prices = _load_prices_cached(tuple(tickers), state.start_date, state.end_date)
    except Exception as exc:
        st.error(f"Failed to download data: {exc}")
        st.stop()

    missing = prices.attrs.get("missing", [])
    if missing:
        st.warning(
            f"No data found for: {', '.join(missing)}. They were dropped from the analysis."
        )

    returns = _returns_cached(prices)
    if returns.empty:
        st.error("No usable returns after cleaning. Try a wider date range.")
        st.stop()

    # Load S&P 500 benchmark (SPY)
    spy_prices = _load_benchmark_cached(CONFIG.data["benchmark_ticker"], state.start_date, state.end_date)
    if not spy_prices.empty:
        spy_returns = spy_prices.pct_change().dropna()
    else:
        spy_returns = pd.Series(dtype=float)
        st.warning("Could not load S&P 500 benchmark (SPY).")

    active_tickers = list(returns.columns)
    st.success(
        f"Loaded **{len(active_tickers)}** assets, "
        f"**{len(returns)}** trading days "
        f"({returns.index.min().date()} → {returns.index.max().date()})."
    )
    return prices, returns, spy_returns


def render() -> None:
    state = get_state()
    render_progress(state.current_step)

    # Header
    col_title, col_reset = st.columns([5, 1])
    with col_title:
        st.markdown(
            "<h1 style='margin-bottom:0'>📊 Your portfolio analysis</h1>",
            unsafe_allow_html=True,
        )
    with col_reset:
        if st.button("🔄 Start over", width="stretch"):
            reset()
            st.rerun()

    # Summary chips
    tickers = [t["symbol"] for t in state.selected_tickers]
    chips = (
        f"`{', '.join(tickers)}`  •  "
        f"{state.start_date} → {state.end_date}  •  "
        f"Allocation: **{state.weighting}**  •  "
        f"Risk-free: **{state.risk_free_rate:.2%}**  •  "
        f"Inflation: **{state.inflation_rate:.2%}**"
    )
    st.caption(chips)

    # Load data
    prices, returns, spy_returns = _load_data()
    active_tickers = list(returns.columns)

    # ---------------- Allocation weights ----------------
    if state.weighting == CONFIG.allocation["methods"][0]:
        try:
            estimation_prices = _load_lookback_prices_cached(
                tuple(active_tickers), state.start_date, WALK_FORWARD_LOOKBACK
            )
            estimation_returns = _returns_cached(estimation_prices).reindex(
                columns=active_tickers
            ).dropna(how="any")
            weights = compute_weights(estimation_returns, state.weighting)
        except Exception as exc:
            st.error(f"Unable to estimate allocation weights from the prior period: {exc}")
            st.stop()
        st.info(
            "Inverse-volatility weights were estimated from the "
            f"{len(estimation_returns)} trading days preceding the analysis window."
        )
    else:
        from manipulator.data_manipulator import equal_weights

        weights = equal_weights(returns)
    equal_w = pd.Series(1.0 / len(active_tickers), index=active_tickers)

    # Portfolio curves
    inv_vol_curve = portfolio_curve(returns, weights)
    equal_curve = portfolio_curve(returns, equal_w)

    # S&P 500 curve
    if not spy_returns.empty:
        spy_curve = (1 + spy_returns).cumprod()
    else:
        spy_curve = None

    # ---------------- Allocation charts ----------------
    st.subheader("Allocation")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{state.weighting} weights**")
        st.pyplot(plot_weights_pie(weights, f"{state.weighting} Allocation"))
        st.dataframe(
            (weights.to_frame("Weight") * 100).round(2),
            width="stretch",
        )
    with c2:
        st.markdown("**Equal-weight (benchmark)**")
        st.pyplot(plot_weights_pie(equal_w, "Equal-Weight Allocation"))
        st.dataframe(
            (equal_w.to_frame("Weight") * 100).round(2),
            width="stretch",
        )

    # ---------------- Price history & cumulative returns ----------------
    st.subheader("Price history & growth")
    st.pyplot(plot_price_history(prices))

    cum_curves = {f"{state.weighting}": inv_vol_curve, "Equal Weight": equal_curve}
    if spy_curve is not None:
        # Align SPY to the same index
        spy_aligned = spy_curve.reindex(inv_vol_curve.index).ffill()
        if not spy_aligned.empty:
            cum_curves["S&P 500 (SPY)"] = spy_aligned
    st.pyplot(plot_cumulative_returns(cum_curves))

    # ---------------- Per-asset statistics ----------------
    st.subheader("Per-asset statistics")
    asset_summary = summary_table(returns, weights, risk_free_rate=state.risk_free_rate, trading_days=TRADING_DAYS)
    asset_summary_display = asset_summary.copy()
    asset_summary_display["Weight"] = asset_summary_display["Weight"].map(
        lambda x: f"{x * 100:.2f} %"
    )
    asset_summary_display["Return Contribution"] = asset_summary_display[
        "Return Contribution"
    ].map(lambda x: f"{x * 100:.2f} %")
    asset_summary_display["Annualized Return"] = asset_summary_display[
        "Annualized Return"
    ].map(_format_pct_signed)
    asset_summary_display["Annualized Volatility"] = asset_summary_display[
        "Annualized Volatility"
    ].map(_format_pct)
    asset_summary_display["Sharpe Ratio"] = asset_summary_display["Sharpe Ratio"].map(
        lambda x: f"{x:.2f}" if pd.notna(x) else "—"
    )
    st.dataframe(asset_summary_display, width="stretch")

    # ---------------- Portfolio-level metrics (nominal) ----------------
    st.subheader("Portfolio-level metrics (nominal)")
    port_metrics = perf_metrics(returns, weights, state.risk_free_rate)
    eq_metrics = perf_metrics(returns, equal_w, state.risk_free_rate)
    port_sharpe = port_metrics["sharpe_ratio"]
    eq_sharpe = eq_metrics["sharpe_ratio"]
    st.caption(
        "Sharpe = (annualized return − annual risk-free rate) ÷ annualized volatility."
    )
    # S&P 500 metrics
    spy_sharpe = None
    if not spy_returns.empty:
        benchmark_metrics = calculate_return_metrics(
            spy_returns, state.risk_free_rate, TRADING_DAYS
        )
        spy_sharpe = benchmark_metrics.sharpe_ratio
        spy_metrics = {
            "annualized_return": benchmark_metrics.annualized_return,
            "annualized_volatility": benchmark_metrics.annualized_volatility,
            "sharpe_ratio": benchmark_metrics.sharpe_ratio,
        }
    else:
        spy_metrics = None

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Annualized Return", _format_pct(port_metrics["annualized_return"]))
    m2.metric(
        "Annualized Volatility", _format_pct(port_metrics["annualized_volatility"])
    )
    m3.metric("Sharpe (selected)", f"{port_sharpe:.2f}")
    m4.metric("Sharpe (equal)", f"{eq_sharpe:.2f}")

    if spy_metrics:
        b1, b2, b3 = st.columns(3)
        b1.metric("S&P 500 Return", _format_pct(spy_metrics["annualized_return"]))
        b2.metric(
            "S&P 500 Volatility", _format_pct(spy_metrics["annualized_volatility"])
        )
        b3.metric(
            "S&P 500 Sharpe", f"{spy_sharpe:.2f}" if pd.notna(spy_sharpe) else "—"
        )

    # ---------------- Real (inflation-adjusted) metrics ----------------
    if state.inflation_rate > 0:
        st.subheader("Portfolio-level metrics (real, inflation-adjusted)")
        real_metrics = compute_real_metrics(
            returns, weights, state.risk_free_rate, state.inflation_rate
        )
        eq_real_metrics = compute_real_metrics(
            returns, equal_w, state.risk_free_rate, state.inflation_rate
        )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric(
            "Real Annualized Return", _format_pct(real_metrics["annualized_return"])
        )
        r2.metric(
            "Real Annualized Volatility",
            _format_pct(real_metrics["annualized_volatility"]),
        )
        r3.metric("Real Sharpe (selected)", f"{real_metrics['sharpe_ratio']:.2f}")
        r4.metric("Real Sharpe (equal)", f"{eq_real_metrics['sharpe_ratio']:.2f}")

        if spy_metrics:
            spy_real_metrics = calculate_real_return_metrics(
                spy_returns,
                state.risk_free_rate,
                state.inflation_rate,
                TRADING_DAYS,
            )
            spy_real = {
                "annualized_return": spy_real_metrics.annualized_return,
                "annualized_volatility": spy_real_metrics.annualized_volatility,
                "sharpe_ratio": spy_real_metrics.sharpe_ratio,
            }
            s1, s2, s3 = st.columns(3)
            s1.metric("S&P 500 Real Return", _format_pct(spy_real["annualized_return"]))
            s2.metric(
                "S&P 500 Real Volatility",
                _format_pct(spy_real["annualized_volatility"]),
            )
            s3.metric("S&P 500 Real Sharpe", f"{spy_real['sharpe_ratio']:.2f}")

    # ---------------- Distribution & drawdown ----------------
    st.subheader("Return distribution & risk")
    port_rets = returns[weights.index] @ weights

    d1, d2 = st.columns(2)
    with d1:
        st.pyplot(plot_returns_distribution(port_rets, "Portfolio Daily Returns"))
    with d2:
        st.pyplot(plot_drawdown(inv_vol_curve, "Portfolio Drawdown"))

    if state.inflation_rate > 0:
        st.markdown("**Real (inflation-adjusted) return distribution**")
        real_port_rets = apply_inflation_adjustment(
            port_rets.to_frame("Portfolio"), state.inflation_rate
        )["Portfolio"]
        st.pyplot(
            plot_returns_distribution(real_port_rets, "Real Portfolio Daily Returns")
        )

    # ---------------- Correlation ----------------
    st.subheader("Correlation matrix")
    st.pyplot(plot_correlation_heatmap(returns.corr(), "Asset Return Correlations"))

    # ---------------- Monte Carlo ----------------
    if state.run_mc:
        st.subheader("🎲 Monte Carlo projection")
        seed = int(state.mc_seed) if state.mc_seed else None
        aligned_weights = weights.reindex(returns.columns).to_numpy()
        daily_mu = returns.mean().to_numpy()
        daily_cov = returns.cov().to_numpy()

        with st.spinner(f"Running {state.simulation_count:,} simulations…"):
            mc = MonteCarloSimulation(
                weights=aligned_weights,
                mean_returns=daily_mu,
                cov_matrix=daily_cov,
                account_balance=state.account_balance,
                trading_years=state.trading_years,
                simulation_count=state.simulation_count,
                trading_days_per_year=TRADING_DAYS,
                max_total_paths=CONFIG.monte_carlo['max_total_paths'],
                seed=seed,
            )
            stats = mc.summary(tuple(CONFIG.monte_carlo['percentiles']))
            paths = mc.get_paths()
            finals = mc.get_final_values()

        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Median final", _format_money(stats["median_final"]))
        x2.metric("Mean final", _format_money(stats["mean_final"]))
        x3.metric("5th percentile", _format_money(stats["percentiles"][5]))
        x4.metric("95th percentile", _format_money(stats["percentiles"][95]))

        y1, y2, y3 = st.columns(3)
        y1.metric("Worst-case final", _format_money(stats["min_final"]))
        y2.metric("Probability of profit", f"{stats['prob_profit']:.1%}")
        y3.metric(
            "Median max drawdown",
            f"{stats['max_drawdown_median']:.2%}",
        )

        st.pyplot(plot_monte_carlo_paths(paths, state.account_balance))
        st.pyplot(plot_monte_carlo_distribution(finals, state.account_balance))

        with st.expander("Show full percentile table"):
            pct_df = pd.DataFrame(
                {
                    "Percentile": list(stats["percentiles"].keys()),
                    "Final value": list(stats["percentiles"].values()),
                }
            )
            pct_df["Final value"] = pct_df["Final value"].map(_format_money)
            st.dataframe(pct_df, width="stretch", hide_index=True)

    # Footer with action buttons
    st.markdown("---")
    b1, b2, b3 = st.columns([1, 1, 2])
    with b1:
        if st.button("← Edit Monte Carlo", width="stretch"):
            state.current_step = STEP_MONTE_CARLO
            st.rerun()
    with b2:
        if st.button("← Edit tickers", width="stretch"):
            state.current_step = STEP_TICKERS
            st.rerun()

    st.caption(
        "Data: Yahoo Finance via `yfinance`. Charts: matplotlib + seaborn. "
        f"Weight estimation uses the prior {WALK_FORWARD_LOOKBACK} trading days. "
        "Past performance is not indicative of future results."
    )









