# Portfolio Check-up

[![CI](https://github.com/Sai181006/portfolio_optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/Sai181006/portfolio_optimization/actions/workflows/ci.yml)
[![Live prices](https://github.com/Sai181006/portfolio_optimization/actions/workflows/live.yml/badge.svg)](https://github.com/Sai181006/portfolio_optimization/actions/workflows/live.yml)

Most portfolio tools show you an "optimal" mix. This one starts from the shares you already own
and asks a harder question: **is changing anything worth it?**

A change has to beat doing nothing, after fees and tax, before the app supports it. Often the
honest answer is no.

### [Try the live app](https://portfolio-checkup.streamlit.app)

It opens on a made-up portfolio. For real Indian shares at real prices, choose
**My holdings > Try real shares**.

![The app's Overview, Risk and Rebalance pages](docs/images/demo.gif)

## What it does

| Page | Question it answers |
|---|---|
| **Overview** | What is it worth, did it beat an index fund, and does anything stand out? |
| **Risk** | Which holding causes the risk, and what would a crash cost me? |
| **Rebalance** | Which shares would I trade, what would fees and tax be, and is it worth it? |
| **Strategy lab** | How do seven allocation rules compare on any list of tickers? |

Type in your holdings or upload a broker's CSV. Indian and US shares can be mixed. Trades come in
whole shares, with Indian delivery charges and capital gains tax. Holdings are never saved.

## How it decides

1. Seven target mixes are tested against keeping yours, month by month, using only prices known
   at the time.
2. Each difference gets a range of plausible values, and the p-values are corrected for trying
   seven ideas. Testing targets until one looks good does not work here.
3. Risk has to fall twice: in the estimate for your exact trades, and in the month-by-month test.

| Evidence | Risk falls by a tenth or more | Cost | Answer |
|---|---|---|---|
| Better | any | any | Supported |
| Worse | any | any | Not supported |
| Not proven | yes | up to 1% | Worth it for lower risk, not for higher returns |
| Not proven | yes | above 1% | Not supported: new money avoids the tax |
| Not proven | no | any | Not worth it |

## What I found

**Optimising did not reliably beat holding equal amounts.** I tested the strategies from 2012 to
2026 on three groups of US assets, after trading costs. These are Sharpe ratios, the return earned
for the risk taken:

| Strategy | Multi-asset ETFs | Sector ETFs | Large stocks |
|---|---|---|---|
| Equal weight | 0.50 | 0.77 | **1.09** |
| Risk parity | 0.43 | 0.78 | 1.06 |
| Hierarchical risk parity | 0.30 | **0.80** | 0.98 |
| Minimum variance | 0.39 | 0.68 | 0.84 |
| Max Sharpe (shrunk) | 0.50 | 0.62 | 0.82 |
| Minimum CVaR | 0.30 | 0.63 | 0.78 |
| Max Sharpe (sample) | 0.50 | 0.59 | 0.76 |

Where a strategy did score higher, the gap was small enough to be luck. Max Sharpe also traded 8 to
16 times as much. Two machine learning models did no better
([details](docs/ML_EXPERIMENT.md)). Full tables: [docs/RESULTS.md](docs/RESULTS.md).

**Real prices broke what made-up prices could not.** Yahoo Finance lists a gold fund at 1/100 of
its price for two days in 2019. That one fault made a test portfolio's yearly volatility read 717%
instead of 16%. The app now ignores such prices and says so, and a weekly job checks live data.

## How it is built

```mermaid
flowchart LR
  U["Web app, API,<br/>command line"] --> P["Portfolio<br/>value, risk, tax"]
  Y["Tiingo or Yahoo,<br/>then saved prices"] --> P
  P --> Q["Queue"]
  Q --> W["Worker processes<br/>month-by-month test"]
  W --> A["Is it worth it?"]
```

- **One slow test, many users.** Tests run in separate processes and identical requests share one
  result. Slowest reply, measured over HTTP on two CPU cores:

  | | Before | After |
  |---|---|---|
  | 8 people, different requests | 62 s | 30 s |
  | 8 people, same request | 63 s | 6.6 s |

- **Prices that survive an outage.** If one provider fails, the next is tried, then older saved
  prices, marked with their date.
- **Checked on every push to `main`.** Tests, types and lint run on Python 3.11 to 3.13, with a load test
  and a Docker build that starts the app.

The reasons behind each choice, and what I left out: [docs/DESIGN.md](docs/DESIGN.md).

**Stack:** Python, pandas, SciPy, scikit-learn, Streamlit, FastAPI, Plotly, Docker, GitHub Actions

## Run it yourself

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/Sai181006/portfolio_optimization.git
cd portfolio_optimization
uv sync
uv run streamlit run app.py
```

```
uv run uvicorn portopt.api:app       # the API, with interactive docs at /docs
uv run pytest                        # the tests, no network needed
```

Commands, API endpoints, price sources, Docker, the Zerodha connection and the formulas are in
[docs/USAGE.md](docs/USAGE.md).

## Limits

- The test leans toward keeping your mix, because you picked it already knowing how those shares
  did. The app says so next to every answer.
- Holdings are a snapshot: dividends paid out and shares already sold are not counted.
- The 2012 to 2026 study uses today's list of companies, which flatters every strategy on large
  stocks.
- The Zerodha connection is tested against a stand-in server, not yet a real account.
- Tax is an estimate for listed Indian shares, not tax advice.

For education only. This is not investment advice, and past performance does not predict future
results.
