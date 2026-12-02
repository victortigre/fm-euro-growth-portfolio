"""
Euro Growth Portfolio — backtest engine.

This module is a faithful, line-for-line port of the allocation-rule engine in the
group notebook `Data_and_rule_evidence_v7.ipynb`. Given the same price data it
produces bit-identical daily returns, so the Streamlit app reproduces the
notebook's numbers and passes the notebook's `check_app()` within 1e-8.

Nothing here imports Streamlit, so it can be run and tested on its own.
"""

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Inputs and assumptions — identical to the notebook (Section 2).
# --------------------------------------------------------------------------- #
START = "2011-01-01"
END = "2025-12-31"                 # last day included: 15 full calendar years, 2011-2025
DOWNLOAD_START = "2010-12-01"      # one extra month, so the first return of 2011 can be computed
DOWNLOAD_END = "2026-01-01"        # yfinance does not include the end date itself
PERIODS_PER_YEAR = 252             # daily data

# Instruments: all traded on Xetra, quoted in EUR, no income paid out
ASSETS = {
    "SXR8.DE": "US equities (S&P 500)",
    "XSX6.DE": "European equities (STOXX Europe 600)",
    "XGLE.DE": "Euro government bonds",
    "4GLD.DE": "Gold",
}
BENCHMARK = {"EUNL.DE": "Benchmark: MSCI World"}
NAMES = {**ASSETS, **BENCHMARK}

# Target weights
WEIGHTS = pd.Series({"SXR8.DE": 0.50, "XSX6.DE": 0.30, "XGLE.DE": 0.15, "4GLD.DE": 0.05})
assert abs(WEIGHTS.sum() - 1) < 1e-12

# Rebalancing, trading costs and contributions (defaults that reproduce the notebook)
REBAL_FREQ = "Y"      # annual rebalancing ("Q" = quarterly)
TC_RATE = 0.001       # 0.10% of the value traded
CONTRIBUTION = 1.0    # one quarterly contribution (results scale with it)

# Risk-free rate: euro-area 3-month interbank rate, % per year, monthly average (OECD data via FRED)
RF_SERIES = "IR3TIB01EZM156N"

LABELS = {
    "reb": "Active rebalancing",
    "drift": "Fixed contribution weights",
    "bench": "MSCI World (benchmark)",
}


# --------------------------------------------------------------------------- #
# Data retrieval (notebook Sections 3, 6).
# --------------------------------------------------------------------------- #
def load_prices():
    """Adjusted daily closes in EUR for the four assets and the benchmark."""
    import yfinance as yf

    tickers = list(ASSETS) + list(BENCHMARK)
    data = yf.download(
        tickers,
        start=DOWNLOAD_START,
        end=DOWNLOAD_END,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    prices = data["Close"].reindex(columns=tickers)
    if getattr(prices.index, "tz", None) is not None:
        prices.index = prices.index.tz_localize(None)  # so dates align with other series

    # Coverage: every instrument must be priced before the sample starts.
    first_obs = prices.apply(lambda s: s.first_valid_index())
    late = [t for t, d in first_obs.items() if d is None or d >= pd.Timestamp(START)]
    if late:
        raise ValueError(
            f"No price before {START} for {late}. Replace these tickers or move START."
        )

    # Isolated gaps are missing rows on a single exchange, not holidays: fill with the
    # previous close (zero return that day; the move shows up the next day).
    prices = prices.ffill(limit=3)
    if not prices.loc[START:END].notna().all().all():
        raise ValueError("Gaps longer than 3 days inside the sample: inspect the data.")
    return prices


def compute_returns(prices):
    """Daily simple returns of the four assets and of the benchmark, 2011-2025."""
    returns = prices[list(ASSETS)].pct_change().loc[START:END]
    bench_returns = prices[list(BENCHMARK)[0]].pct_change().loc[START:END]
    assert returns.notna().all().all() and bench_returns.notna().all()
    return returns, bench_returns


def load_risk_free(returns_index):
    """Euro 3-month interbank rate from FRED, as a per-trading-day series."""
    rf_annual = pd.read_csv(
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={RF_SERIES}",
        index_col=0,
        parse_dates=True,
    ).iloc[:, 0] / 100
    rf_annual.index = rf_annual.index.to_period("M")
    rf = pd.Series(
        rf_annual.reindex(returns_index.to_period("M")).values,
        index=returns_index,
        name="Risk-free",
    ) / PERIODS_PER_YEAR
    assert rf.notna().all(), "Risk-free rate missing for part of the sample"
    return rf


# --------------------------------------------------------------------------- #
# Trading calendar (notebook Section 9, cell "Last trading day of each quarter").
# --------------------------------------------------------------------------- #
def period_end_dates(returns, freq):
    """Last trading day of each period of `freq`, excluding the very last day.

    `freq` is a pandas period code ('Y', 'Q', 'M'); `None` returns an empty set
    (used for 'no rebalancing' and for 'lump sum, no recurring contributions').
    """
    if freq is None:
        return set()
    days = returns.index.to_series()
    ends = days.groupby(days.index.to_period(freq)).max()
    return set(ends[ends < days.iloc[-1]])


def trading_dates(returns, contribution_freq="Q", rebal_freq=REBAL_FREQ):
    """Contribution dates and rebalancing dates for the given frequencies."""
    return period_end_dates(returns, contribution_freq), period_end_dates(returns, rebal_freq)


# --------------------------------------------------------------------------- #
# The backtest — copied verbatim from the notebook so results are identical.
# --------------------------------------------------------------------------- #
def simulate(returns, weights, contribution_dates, rebalance_dates,
             contribution=CONTRIBUTION, tc=TC_RATE):
    w = weights[returns.columns].values
    holdings = contribution * w * (1 - tc)      # first contribution, invested at the close before the sample starts
    port_ret, value, traded, weight_path = [], [], [], []

    for date, r in returns.iterrows():
        start_value = holdings.sum()
        holdings = holdings * (1 + r.values)    # today's market move
        flow, trade = 0.0, 0.0

        if date in contribution_dates:          # new money at the close, at the target weights
            holdings = holdings + contribution * w * (1 - tc)
            flow, trade = contribution, contribution

        if date in rebalance_dates:             # back to the target weights at the close
            total = holdings.sum()
            turnover = np.abs(total * w - holdings).sum()
            holdings = (total - tc * turnover) * w
            trade += turnover

        port_ret.append((holdings.sum() - flow) / start_value - 1)   # return excluding the new money
        value.append(holdings.sum())
        traded.append(trade)
        weight_path.append(holdings / holdings.sum())

    result = pd.DataFrame({"return": port_ret, "value": value, "traded": traded}, index=returns.index)
    weight_path = pd.DataFrame(weight_path, index=returns.index, columns=returns.columns)
    return result, weight_path


# --------------------------------------------------------------------------- #
# Performance measures against the benchmark (notebook Section 10).
# --------------------------------------------------------------------------- #
def performance(r, bench, rf):
    excess, excess_bench = r - rf, bench - rf
    beta, alpha = np.polyfit(excess_bench, excess, 1)       # slope, intercept
    active = r - bench
    tracking_error = active.std() * np.sqrt(PERIODS_PER_YEAR)
    wealth = (1 + r).cumprod()
    return pd.Series({
        "Ann. average return (%)": r.mean() * PERIODS_PER_YEAR * 100,
        "Ann. volatility (%)": r.std() * np.sqrt(PERIODS_PER_YEAR) * 100,
        "Sharpe ratio": excess.mean() / excess.std() * np.sqrt(PERIODS_PER_YEAR),
        "Alpha (% a year)": alpha * PERIODS_PER_YEAR * 100,
        "Beta": beta,
        "Tracking error (%)": tracking_error * 100,
        "Information ratio": active.mean() * PERIODS_PER_YEAR / tracking_error if tracking_error > 1e-12 else np.nan,
        "Max drawdown (%)": (wealth / wealth.cummax() - 1).min() * 100,
    })


# --------------------------------------------------------------------------- #
# Convenience wrapper for the app: one scenario -> its daily return series.
# --------------------------------------------------------------------------- #
def run_scenario(returns, weights=WEIGHTS, rebal_freq=REBAL_FREQ,
                 contribution_freq="Q", tc=TC_RATE):
    """
    Run one management rule. `rebal_freq=None` means no rebalancing;
    `contribution_freq=None` means a single lump sum at the start.

    The default (rebal_freq='Y', contribution_freq='Q', WEIGHTS, TC_RATE) reproduces
    the notebook's 'Quarterly contributions, rebalanced' scenario exactly.
    """
    c_dates = period_end_dates(returns, contribution_freq)
    r_dates = period_end_dates(returns, rebal_freq)
    result, weight_path = simulate(returns, weights, c_dates, r_dates, tc=tc)
    return result, weight_path, c_dates, r_dates


# --------------------------------------------------------------------------- #
# Extra analytics ported from the notebook (rolling beta/alpha, drawdowns,
# calendar returns, Monte Carlo projection).
# --------------------------------------------------------------------------- #
def rolling_beta_alpha(port_returns, bench_returns, rf, window=252):
    """Rolling beta and annualised alpha (% a year), notebook Section 10."""
    s = bench_returns - rf
    p = port_returns - rf
    beta = p.rolling(window).cov(s) / s.rolling(window).var()
    alpha = p.rolling(window).mean() - beta * s.rolling(window).mean()
    return beta, alpha * PERIODS_PER_YEAR * 100


def drawdown_series(returns):
    """Fraction below the previous peak, on daily data."""
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def calendar_returns(returns):
    """Calendar-year total returns (fraction), notebook Section 8."""
    return (1 + returns).groupby(returns.index.year).prod() - 1


def monte_carlo(ann_return_pct, ann_vol_pct, years=20, contribution=1.0,
                n_sim=10_000, seed=2270):
    """
    Monte Carlo of 'save `contribution` each quarter for `years` years', notebook
    Section "Monte Carlo: possible outcomes over 20 years".

    Draws quarterly returns ~ Normal(annual mean / 4, annual vol / sqrt(4)) and adds
    one contribution at the start of each quarter. Uses the same legacy RNG and seed
    as the notebook, so with the default-scenario mean/vol it reproduces it exactly.
    Returns (paths[n_sim, T], final_wealth[n_sim], deterministic[T]).
    """
    T = years * 4
    mu = ann_return_pct / 100 / 4
    sigma = ann_vol_pct / 100 / np.sqrt(4)

    np.random.seed(seed)
    R = np.random.normal(mu, sigma, (n_sim, T))   # row-major == notebook's per-sim draws
    paths = np.zeros((n_sim, T))
    wealth = np.zeros(n_sim)
    for t in range(T):
        wealth = (wealth + contribution) * (1 + R[:, t])
        paths[:, t] = wealth
    final_wealth = paths[:, -1]

    det = np.zeros(T)
    w = 0.0
    for t in range(T):
        w = (w + contribution) * (1 + mu)
        det[t] = w
    return paths, final_wealth, det
