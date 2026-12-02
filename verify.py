"""
Correctness gate: confirm the engine reproduces the notebook's reference values.

Notebook `Data_and_rule_evidence_v7.ipynb` reference values (Section 11):

                                      Final 1 EUR   Ann. return %   Ann. vol %
    Quarterly contributions, rebalanced   4.6151        10.8728       12.2289
    Quarterly contributions, no selling   4.9987        11.5126       13.1044
    Lump sum, rebalanced                  4.6294        10.8930       12.2276
    Lump sum, buy-and-hold                5.2342        11.8774       13.5530

Monte Carlo (seed 2270, save 1/quarter for 20 years, default-scenario mean/vol):
    deterministic 285, mean 284, median 264, 5th 143, 95th 497, P(below det) 58.6%

Yahoo back-adjusts historical prices, so a live download need not match to 1e-8 —
but it should be within a few parts in 1e-3.
"""

import numpy as np
import pandas as pd

import portfolio as pf

REFERENCE = {
    # (contribution_freq, rebal_freq): (final, ann_ret, ann_vol)
    ("Q", "Y"):   (4.6151, 10.8728, 12.2289),   # default / check_app case
    ("Q", None):  (4.9987, 11.5126, 13.1044),
    (None, "Y"):  (4.6294, 10.8930, 12.2276),
    (None, None): (5.2342, 11.8774, 13.5530),
}
NAMES = {
    ("Q", "Y"):   "Quarterly contributions, rebalanced (default)",
    ("Q", None):  "Quarterly contributions, no selling",
    (None, "Y"):  "Lump sum, rebalanced",
    (None, None): "Lump sum, buy-and-hold",
}
MC_REF = {"deterministic": 285, "mean": 284, "median": 264, "p5": 143, "p95": 497, "p_below": 0.586}


def stats(twr):
    final = (1 + twr).prod()
    ann_ret = twr.mean() * pf.PERIODS_PER_YEAR * 100
    ann_vol = twr.std() * np.sqrt(pf.PERIODS_PER_YEAR) * 100
    return final, ann_ret, ann_vol


def main():
    print("Downloading prices (yfinance) and risk-free rate (FRED)...")
    prices = pf.load_prices()
    returns, bench_returns = pf.compute_returns(prices)
    rf = pf.load_risk_free(returns.index)
    print(f"{len(returns)} trading days, {returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y}\n")

    print(f"{'Scenario':<48}{'Final':>9}{'AnnRet%':>9}{'AnnVol%':>9}   vs reference")
    worst = 0.0
    for key, name in NAMES.items():
        c_freq, r_freq = key
        result, _, _, _ = pf.run_scenario(returns, rebal_freq=r_freq, contribution_freq=c_freq)
        twr = result["return"]
        f, r, v = stats(twr)
        rf_, rr_, rv_ = REFERENCE[key]
        df = [abs(f - rf_), abs(r - rr_), abs(v - rv_)]
        worst = max(worst, max(df))
        flag = "ok" if max(df) < 0.05 else "CHECK"
        print(f"{name:<48}{f:>9.4f}{r:>9.4f}{v:>9.4f}   "
              f"ref {rf_:.4f}/{rr_:.4f}/{rv_:.4f}  [{flag}]")
    print(f"\nLargest absolute difference to reference: {worst:.4f}")

    # Table 1 for the default scenario.
    reb, _, c_dates, _ = pf.run_scenario(returns, rebal_freq="Y", contribution_freq="Q")
    perf = pf.performance(reb["return"], bench_returns, rf)
    print("\nTable 1 (Active rebalancing vs MSCI World):")
    print(perf.round(2).to_string())

    # Monte Carlo check: reproduce the notebook's numbers with the default mean/vol.
    paths, final_wealth, det = pf.monte_carlo(perf["Ann. average return (%)"], perf["Ann. volatility (%)"])
    mc = {
        "deterministic": det[-1], "mean": final_wealth.mean(), "median": np.median(final_wealth),
        "p5": np.percentile(final_wealth, 5), "p95": np.percentile(final_wealth, 95),
        "p_below": np.mean(final_wealth < det[-1]),
    }
    print("\nMonte Carlo (should match notebook):")
    mc_ok = True
    for k, ref in MC_REF.items():
        got = mc[k]
        tol = 0.02 if k == "p_below" else 3
        ok = abs(got - ref) <= tol
        mc_ok &= ok
        shown = f"{got:.3f}" if k == "p_below" else f"{got:.0f}"
        print(f"  {k:<14} {shown:>8}   ref {ref}   [{'ok' if ok else 'CHECK'}]")

    print("\nVERDICT:",
          "ENGINE + MC FAITHFUL" if (worst < 0.05 and mc_ok) else "DIFFERENCE TOO LARGE — INVESTIGATE")


if __name__ == "__main__":
    main()
