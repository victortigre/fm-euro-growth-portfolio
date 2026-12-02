# Euro Growth Portfolio — interactive app

Companion app for the **2270 Financial Modeling** group assignment. It lets a
prospective investor change the portfolio's main management assumption — whether
it is **rebalanced** — and see how that changes performance against the **MSCI
World** benchmark.

The app reuses the group notebook's backtest engine (`portfolio.py`), so with its
default settings it reproduces the prospectus numbers exactly.

**Live app:** https://fm-euro-growth-portfolio.streamlit.app/
**Repository:** https://github.com/victortigre/fm-euro-growth-portfolio
**Notebook:** `Data_and_rule_evidence_v7.ipynb` (group submission)

---

## The strategy

A simple, low-cost global portfolio for a long-horizon euro investor, held through
EUR-quoted accumulating ETFs on Xetra.

| Asset | Ticker | Weight |
|---|---|---|
| iShares Core S&P 500 | SXR8.DE | 50% |
| Xtrackers STOXX Europe 600 | XSX6.DE | 30% |
| Xtrackers Eurozone Government Bond | XGLE.DE | 15% |
| Xetra-Gold (ETC) | 4GLD.DE | 5% |
| **Benchmark** — iShares Core MSCI World | EUNL.DE | — |

- **Sample:** 1 Jan 2011 – 31 Dec 2025, daily, EUR.
- **Rule (default):** annual rebalancing, quarterly contributions, 0.10% trading cost.
- **Risk-free rate:** euro-area 3-month interbank rate (FRED), time-varying.

## What you can change

- **Rebalancing** — annual vs none (the headline assumption).
- **Contributions** — quarterly vs a single lump sum.
- **Trading cost** — 0 to 50 bps (default 10 bps = 0.10%).

Weights, sample period and benchmark are fixed so the app stays consistent with
the prospectus.

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app downloads prices from Yahoo Finance (`yfinance`) and the risk-free rate
from FRED on first load, then caches them for a day.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app from the
   repo, with `app.py` as the entry point.
3. Streamlit installs `requirements.txt` automatically. Paste the resulting public
   URL into the prospectus, the notebook, and above.

## Checking against the notebook

With the default settings the app reproduces the notebook's reference values
(final value of €1 = **4.6151**, annualised return **10.87%**, volatility
**12.23%**). To verify the full series, download the daily returns from the app and
pass them to the notebook's `check_app()` — it passes when every daily return
agrees within 1e-8.

`verify.py` runs the engine against the notebook's four reference scenarios:

```bash
python verify.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `portfolio.py` | Backtest engine (faithful port of the notebook) |
| `verify.py` | Checks the engine against the notebook's reference values |
| `requirements.txt` | Dependencies |

## AI use

Built with assistance from Claude (code scaffolding and the engine port from the
group notebook); all numbers are validated against the notebook. See the group's
AI-use log for details.

_Educational project — not investment advice._
