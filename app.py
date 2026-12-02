"""
Euro Growth Portfolio — interactive companion app.

2270 Financial Modeling, group assignment. A prospective investor can change the
portfolio's main assumptions — how often it is rebalanced, how much is contributed,
the backtest window, trading costs (and, to explore, the weights) — and see the
effect on performance, risk, and a 20-year projection against the MSCI World
benchmark.

All calculations reuse the group notebook's engine (`portfolio.py`), so the default
settings reproduce the prospectus numbers exactly.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import portfolio as pf

# --------------------------------------------------------------------------- #
# Page setup and palette
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Euro Growth Portfolio", page_icon="📈", layout="wide")

ACCENT = "#15675a"      # portfolio
BENCH = "#f47230"       # benchmark
BAND = "#15675a"
INK = "#16202b"
MUTED = "#5c6b70"
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # the four assets (notebook colours)

st.markdown(
    """
    <style>
      .block-container {padding-top: 4.5rem; max-width: 1150px;}
      h1, h2, h3 {color: #16202b;}
      [data-testid="stMetricValue"] {font-size: 1.45rem;}
      .small {color: #5c6b70; font-size: 0.85rem;}
      .tag {font-family: ui-monospace, monospace; font-size: 0.75rem; color: #15675a;
            letter-spacing: 0.04em; text-transform: uppercase;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Data — downloaded once and cached
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=60 * 60 * 24, show_spinner="Downloading prices and the risk-free rate...")
def load_data():
    prices = pf.load_prices()
    returns, bench_returns = pf.compute_returns(prices)
    rf = pf.load_risk_free(returns.index)
    return prices, returns, bench_returns, rf


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown("<div class='tag'>2270 Financial Modeling · interactive prospectus</div>", unsafe_allow_html=True)
st.title("Euro Growth Portfolio")
st.markdown(
    "<span class='small'>A simple, low-cost global portfolio for a long-horizon euro investor. "
    "Adjust the assumptions on the left and explore the results across the tabs. "
    "Default settings reproduce the prospectus and the group notebook.</span>",
    unsafe_allow_html=True,
)

try:
    prices, full_returns, full_bench, full_rf = load_data()
except Exception as exc:  # noqa: BLE001
    st.error(
        "Could not download the data (Yahoo Finance / FRED). This is usually a temporary "
        f"rate-limit — wait a moment and rerun.\n\nDetails: {exc}"
    )
    st.stop()

MIN_YEAR, MAX_YEAR = full_returns.index[0].year, full_returns.index[-1].year


# --------------------------------------------------------------------------- #
# Sidebar — assumptions the user can change
# --------------------------------------------------------------------------- #
REBAL_OPTS = {"Annual (prospectus)": "Y", "Quarterly": "Q", "Monthly": "M", "Never (let it drift)": None}
CONTRIB_OPTS = {"Every quarter (prospectus)": "Q", "Every month": "M", "One lump sum at the start": None}

with st.sidebar:
    st.header("Assumptions")

    year_range = st.slider("Backtest period", MIN_YEAR, MAX_YEAR, (MIN_YEAR, MAX_YEAR))
    start, end = f"{year_range[0]}-01-01", f"{year_range[1]}-12-31"

    rebal_label = st.selectbox(
        "Rebalancing", list(REBAL_OPTS), index=0,
        help="How often the portfolio is sold back to its target weights. The prospectus rebalances once a year.",
    )
    rebal_freq = REBAL_OPTS[rebal_label]

    contrib_label = st.selectbox(
        "Contributions", list(CONTRIB_OPTS), index=0,
        help="How the investor adds money. The client saves gradually (quarterly).",
    )
    contribution_freq = CONTRIB_OPTS[contrib_label]

    amount = st.number_input(
        "Initial investment (€)" if contribution_freq is None else "Amount each contribution (€)",
        min_value=0, value=1000, step=100,
        help="Only scales the account balance; it does not change the returns or the metrics.",
    )

    tc_bps = st.slider("Trading cost (bps of value traded)", 0, 50, 10, 5,
                       help="10 bps = 0.10%, the prospectus assumption.")
    tc = tc_bps / 10_000

    with st.expander("Explore: build your own mix"):
        use_custom = st.checkbox("Use my own weights", value=False)
        if use_custom:
            w_us = st.slider("US equities (S&P 500)", 0, 100, 50, 5)
            w_eu = st.slider("European equities (STOXX 600)", 0, 100, 30, 5)
            w_bond = st.slider("Euro government bonds", 0, 100, 15, 5)
            w_gold = st.slider("Gold", 0, 100, 5, 5)
            raw = np.array([w_us, w_eu, w_bond, w_gold], dtype=float)
            if raw.sum() == 0:
                st.warning("Weights are all zero — using the prospectus mix.")
                weights = pf.WEIGHTS.copy()
                use_custom = False
            else:
                weights = pd.Series(raw / raw.sum(), index=list(pf.ASSETS))
                st.caption("Normalised to 100%: " + " · ".join(
                    f"{pf.NAMES[t].split('(')[0].strip()} {weights[t]:.0%}" for t in pf.ASSETS))
        else:
            weights = pf.WEIGHTS.copy()
            st.caption("Prospectus mix: 50 / 30 / 15 / 5.")

    st.divider()
    is_default = (
        year_range == (MIN_YEAR, MAX_YEAR) and rebal_freq == "Y"
        and contribution_freq == "Q" and tc_bps == 10 and not use_custom
    )
    if is_default:
        st.success("Default settings — matches the notebook / prospectus.", icon="✅")
    else:
        st.info("Changed from the prospectus defaults.", icon="🔧")
    st.caption("Benchmark: iShares Core MSCI World. Data: Yahoo Finance + FRED, EUR.")


# --------------------------------------------------------------------------- #
# Slice the data to the chosen window and run the scenario
# --------------------------------------------------------------------------- #
returns = full_returns.loc[start:end]
bench_returns = full_bench.loc[start:end]
rf = full_rf.loc[start:end]

if len(returns) < 60:
    st.warning("That window is too short to be meaningful — widen the backtest period.")
    st.stop()

start_day = prices.index[prices.index < returns.index[0]][-1]

result, weight_path, c_dates, r_dates = pf.run_scenario(
    returns, weights=weights, rebal_freq=rebal_freq, contribution_freq=contribution_freq, tc=tc)
twr = result["return"]

port_perf = pf.performance(twr, bench_returns, rf)
bench_perf = pf.performance(bench_returns, bench_returns, rf)

PORT = "Your portfolio"
cum = (1 + pd.DataFrame({PORT: twr, "MSCI World": bench_returns})).cumprod()
cum = pd.concat([pd.DataFrame(1.0, index=[start_day], columns=cum.columns), cum])

# Account balance (money-weighted): the value path scales with the € amount.
n_contrib = 1 + len(c_dates)
total_invested = amount * n_contrib
balance_path = result["value"] * amount
final_balance = balance_path.iloc[-1]

settings = (f"{rebal_label.split('(')[0].strip()} rebalancing · {contrib_label.lower()} · "
            f"{tc_bps} bps cost · {year_range[0]}–{year_range[1]}"
            + (" · custom weights" if use_custom else ""))


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_over, tab_perf, tab_risk, tab_proj, tab_method = st.tabs(
    ["Overview", "Performance", "Risk", "Projection", "Methodology"])


# ------------------------------- Overview ---------------------------------- #
with tab_over:
    st.subheader("Your portfolio vs MSCI World")
    st.caption(settings)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Annualised return", f"{port_perf['Ann. average return (%)']:.1f}%",
              f"{port_perf['Ann. average return (%)'] - bench_perf['Ann. average return (%)']:+.1f} pp vs benchmark",
              help="Average yearly return of the strategy.")
    c2.metric("Volatility", f"{port_perf['Ann. volatility (%)']:.1f}%",
              f"{port_perf['Ann. volatility (%)'] - bench_perf['Ann. volatility (%)']:+.1f} pp vs benchmark",
              delta_color="inverse", help="Size of the swings — higher means a bumpier ride.")
    c3.metric("Sharpe ratio", f"{port_perf['Sharpe ratio']:.2f}",
              f"{port_perf['Sharpe ratio'] - bench_perf['Sharpe ratio']:+.2f} vs benchmark",
              help="Return earned per unit of risk.")
    c4.metric("Max drawdown", f"{port_perf['Max drawdown (%)']:.1f}%",
              f"{port_perf['Max drawdown (%)'] - bench_perf['Max drawdown (%)']:+.1f} pp vs benchmark",
              help="Worst fall from a previous peak.")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cum.index, y=cum[PORT], name=PORT, line=dict(color=ACCENT, width=2.4)))
    fig.add_trace(go.Scatter(x=cum.index, y=cum["MSCI World"], name="MSCI World (benchmark)",
                             line=dict(color=BENCH, width=2.0)))
    fig.add_hline(y=1, line_width=0.8, line_color=MUTED)
    fig.update_layout(
        title="Growth of €1 (time-weighted, after trading costs)", yaxis_title="Value (start = 1)",
        hovermode="x unified", template="simple_white", height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### If the investor actually saved this much")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total invested", f"€{total_invested:,.0f}",
              help=f"{n_contrib} contribution(s) of €{amount:,.0f}.")
    m2.metric("Final account balance", f"€{final_balance:,.0f}")
    m3.metric("Profit", f"€{final_balance - total_invested:,.0f}",
              f"{final_balance / total_invested:.2f}× money in" if total_invested else None)
    st.caption(
        "This is the money-weighted balance — it counts every euro paid in. It is lower than the "
        "'growth of €1' line above because money added later had less time to compound."
    )

    if not use_custom:
        if rebal_freq is not None:
            st.info(
                "**With rebalancing**, the portfolio is sold back to its target weights, which kept "
                "**volatility and drawdowns lower** than letting the weights drift — for a slightly lower "
                "return. Rebalancing here is **risk control**, not a way to earn more.", icon="🛡️")
        else:
            st.warning(
                "**Without rebalancing**, equities are never trimmed, so the equity share drifts up. That "
                "earned **more over this period because equities rose**, but with **higher volatility and a "
                "deeper drawdown** — more risk than the client originally chose.", icon="⚠️")


# ------------------------------ Performance -------------------------------- #
with tab_perf:
    st.subheader("Performance measures")
    table = pd.DataFrame({PORT: port_perf, "MSCI World (benchmark)": bench_perf})
    st.dataframe(table.style.format("{:.2f}", na_rep="—"), use_container_width=True)

    with st.expander("What do these mean?"):
        st.markdown(
            "- **Annualised return** — the average yearly gain.\n"
            "- **Volatility** — how much returns swing around; higher = riskier.\n"
            "- **Sharpe ratio** — return above the safe rate, per unit of volatility. Higher is better.\n"
            "- **Alpha** — return left over after accounting for market exposure (beta). Positive is good.\n"
            "- **Beta** — how much the portfolio moves with the benchmark (1 = in step, <1 = calmer).\n"
            "- **Tracking error** — how far the portfolio strays from the benchmark.\n"
            "- **Information ratio** — how much it beats the benchmark per unit of that straying.\n"
            "- **Max drawdown** — the worst peak-to-trough fall over the period."
        )
    st.caption(
        "Daily simple returns, annualised with 252 periods. Sharpe uses the euro 3-month rate (FRED). "
        "Alpha and beta are from a regression of excess return on the benchmark's excess return; beta is "
        "not annualised. Portfolio returns are after the trading cost; the benchmark has none deducted."
    )

    st.markdown("##### Calendar-year returns")
    cal = pd.DataFrame({PORT: pf.calendar_returns(twr) * 100, "MSCI World": pf.calendar_returns(bench_returns) * 100})
    figc = go.Figure()
    figc.add_trace(go.Bar(x=cal.index, y=cal[PORT], name=PORT, marker_color=ACCENT))
    figc.add_trace(go.Bar(x=cal.index, y=cal["MSCI World"], name="MSCI World", marker_color=BENCH))
    figc.update_layout(barmode="group", template="simple_white", height=360, yaxis_title="Return (%)",
                       legend=dict(orientation="h", y=1.02, x=0), margin=dict(l=10, r=10, t=30, b=10))
    figc.add_hline(y=0, line_width=0.8, line_color=MUTED)
    st.plotly_chart(figc, use_container_width=True)


# --------------------------------- Risk ------------------------------------ #
with tab_risk:
    st.subheader("Risk")

    st.markdown("##### Drawdown (how far below the previous peak)")
    dd = pd.DataFrame({PORT: pf.drawdown_series(twr) * 100, "MSCI World": pf.drawdown_series(bench_returns) * 100})
    figd = go.Figure()
    figd.add_trace(go.Scatter(x=dd.index, y=dd[PORT], name=PORT, fill="tozeroy",
                              line=dict(color=ACCENT, width=1.2)))
    figd.add_trace(go.Scatter(x=dd.index, y=dd["MSCI World"], name="MSCI World",
                              line=dict(color=BENCH, width=1.2)))
    figd.update_layout(template="simple_white", height=320, yaxis_title="Drawdown (%)",
                       legend=dict(orientation="h", y=1.02, x=0), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(figd, use_container_width=True)

    beta, alpha = pf.rolling_beta_alpha(twr, bench_returns, rf)
    colb, cola = st.columns(2)
    with colb:
        st.markdown("##### Rolling beta (1-year)")
        fb = go.Figure(go.Scatter(x=beta.index, y=beta, line=dict(color=ACCENT)))
        fb.add_hline(y=1, line_dash="dot", line_color=MUTED)
        fb.update_layout(template="simple_white", height=300, yaxis_title="Beta",
                         margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fb, use_container_width=True)
    with cola:
        st.markdown("##### Rolling alpha (1-year, % p.a.)")
        fa = go.Figure(go.Scatter(x=alpha.index, y=alpha, line=dict(color=ACCENT)))
        fa.add_hline(y=0, line_dash="dot", line_color=MUTED)
        fa.update_layout(template="simple_white", height=300, yaxis_title="Alpha (% p.a.)",
                         margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fa, use_container_width=True)

    st.markdown("##### Allocation over time")
    st.caption("With rebalancing the weights stay near target; without it the winners take over — the "
               "picture behind the rebalancing story.")
    figw = go.Figure()
    for t, colour in zip(weight_path.columns, COLOURS):
        figw.add_trace(go.Scatter(x=weight_path.index, y=weight_path[t] * 100, name=pf.NAMES[t],
                                  stackgroup="one", line=dict(width=0.5, color=colour)))
    figw.update_layout(template="simple_white", height=340, yaxis_title="Weight (%)",
                       legend=dict(orientation="h", y=1.02, x=0), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(figw, use_container_width=True)


# ------------------------------ Projection --------------------------------- #
with tab_proj:
    st.subheader("Monte Carlo: possible outcomes if you keep saving")
    st.caption(
        "Draws 10,000 random futures using this scenario's average return and volatility, saving "
        f"€{amount:,.0f} per quarter. Assumes normal, independent returns and no trading costs, so it "
        "probably understates the risk of a crash."
    )
    years = st.slider("Years to project", 5, 30, 20)
    paths, final_wealth, det = pf.monte_carlo(
        port_perf["Ann. average return (%)"], port_perf["Ann. volatility (%)"],
        years=years, contribution=amount)

    q = np.arange(1, years * 4 + 1)
    p5, p25, p50, p75, p95 = (np.percentile(paths, p, axis=0) for p in (5, 25, 50, 75, 95))
    figm = go.Figure()
    figm.add_trace(go.Scatter(x=q, y=p95, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    figm.add_trace(go.Scatter(x=q, y=p5, fill="tonexty", fillcolor="rgba(21,103,90,0.12)",
                              line=dict(width=0), name="5th–95th percentile"))
    figm.add_trace(go.Scatter(x=q, y=p75, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    figm.add_trace(go.Scatter(x=q, y=p25, fill="tonexty", fillcolor="rgba(21,103,90,0.28)",
                              line=dict(width=0), name="25th–75th percentile"))
    figm.add_trace(go.Scatter(x=q, y=p50, line=dict(color=ACCENT, width=2.2), name="Median"))
    figm.add_trace(go.Scatter(x=q, y=det, line=dict(color=INK, width=1.4, dash="dash"),
                              name="Average-return path"))
    figm.update_layout(template="simple_white", height=420, xaxis_title="Quarter", yaxis_title="Account value (€)",
                       hovermode="x unified", legend=dict(orientation="h", y=1.02, x=0),
                       margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(figm, use_container_width=True)

    invested_total = amount * years * 4
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total paid in", f"€{invested_total:,.0f}")
    s2.metric("Median outcome", f"€{np.median(final_wealth):,.0f}")
    s3.metric("Unlucky (5th pct)", f"€{np.percentile(final_wealth, 5):,.0f}")
    s4.metric("Lucky (95th pct)", f"€{np.percentile(final_wealth, 95):,.0f}")
    st.caption(f"Chance of ending below the simple average-return path: "
               f"{np.mean(final_wealth < det[-1]):.0%}. Half of outcomes fall between "
               f"€{np.percentile(final_wealth, 25):,.0f} and €{np.percentile(final_wealth, 75):,.0f}.")


# ------------------------------ Methodology -------------------------------- #
with tab_method:
    st.subheader("How this works")
    left, right = st.columns(2)

    with left:
        st.markdown("##### Holdings")
        holdings = pd.DataFrame({
            "Asset": [pf.NAMES[t] for t in pf.ASSETS],
            "Weight": [f"{weights[t]:.0%}" for t in pf.ASSETS],
        })
        st.dataframe(holdings, use_container_width=True, hide_index=True)
        st.markdown(
            "<span class='small'>Benchmark: iShares Core MSCI World (EUNL.DE). Prices from Yahoo Finance "
            "(`yfinance`, auto-adjusted, EUR), risk-free rate from FRED (euro 3-month rate). Daily simple "
            "returns, annualised with 252. Portfolio returns are after trading costs.</span>",
            unsafe_allow_html=True)

    with right:
        st.markdown("##### Check against the notebook")
        st.markdown(
            "<span class='small'>With the default settings this reproduces the notebook's reference "
            "values. Download the daily returns and pass them to the notebook's <code>check_app()</code> "
            "to confirm a match within 1e-8.</span>", unsafe_allow_html=True)
        st.metric("Final value of €1 (time-weighted)", f"{(1 + twr).prod():.4f}",
                  help="Notebook reference for the default scenario: 4.6151")
        csv = twr.rename("return").to_frame()
        csv.index.name = "date"
        st.download_button("Download daily returns (CSV)", data=csv.to_csv(),
                           file_name="app_returns.csv", mime="text/csv")

    st.divider()
    st.caption(
        "Educational project for 2270 Financial Modeling — not investment advice. Built with assistance "
        "from Claude (engine ported from the group notebook; all numbers validated against it). "
        "See the group's AI-use log."
    )
