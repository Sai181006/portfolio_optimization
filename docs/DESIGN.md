# Design

## Layers

```mermaid
flowchart TB
  subgraph Interfaces
    W["Web pages<br/>views/"]
    A["API<br/>api.py"]
    C["Command line<br/>cli.py"]
  end
  subgraph Decisions
    K["Health check<br/>checkup.py"]
    R["Trades, fees, tax<br/>rebalance.py"]
    D["Is it worth it?<br/>decision.py"]
  end
  J["Queue, shared results<br/>and worker processes<br/>jobs.py"]
  P["Valued portfolio<br/>portfolio.py"]
  M["Calculations<br/>exposure, scenarios, optimize,<br/>strategies, backtest, verdict"]
  subgraph Data
    H["Holdings and CSV files<br/>holdings.py"]
    B["Zerodha, read only<br/>broker.py"]
    X["Currency conversion<br/>currency.py"]
    F["Fallback and cache<br/>data.py"]
    S["Tiingo, Yahoo Finance<br/>sources.py"]
  end
  W --> K & R & D
  A --> K & R & D
  C --> K
  K & R & D --> P
  K & R --> M
  D -->|slow test| J --> M
  P --> H & X & F
  W --> B --> H
  F --> S
```

Arrows point one way: calculations know nothing about the web, and providers know nothing
about portfolios. Each layer can be tested alone.

## Decisions

**One portfolio object for every interface.** `portfolio.build()` turns lots into a valued,
single-currency portfolio. The app, the API and the command line all start there, so they
cannot disagree about what a portfolio is worth.

**Prices are passed in.** `build()` takes a `fetch` function. Tests and the demo supply their
own, so no test needs a network and the demo uses the same code as real holdings.

**Values do not change after they are made.** Lots, portfolios, plans and decisions are
frozen dataclasses. A page can cache them without another page altering them.

**All targets are tested together.** An earlier version tested the target on screen. A user
could then try seven and trust the one that looked good. The test now covers all of them and
corrects the p-values.

**Rules, not a model, for the health check.** Every finding can be explained in one sentence
and its limit is shown on the page.

**Failures that a user can fix are errors; the rest are notes.** A misspelled ticker stops the
page. A missing benchmark only hides the comparison.

**Nothing about the user is stored.** No accounts or database. Holdings live in memory and
can be downloaded as a file. A background job can be read for 15 minutes. The last 64 test
results stay in memory until newer ones replace them; they hold the mix, not the amounts. The
price cache on disk holds tickers and prices only.

**The slow test runs in worker processes.** It is pure calculation, and Python threads take
turns at that. Eight people in eight threads each waited for all eight tests. Now tests queue
for a few workers, and the web process stays free to answer.

| Slowest reply, 2 CPU cores | Before | After |
|---|---|---|
| 1 person | 6.4 s | 5.8 s |
| 8 people, different requests | 62.3 s | 30.1 s |
| 8 people, same request | 63.0 s | 6.6 s |
| Health check meanwhile (95th percentile, different requests) | 313 ms | 11 ms |

Measured over HTTP with `scripts/load_test.py`: made-up prices, seven holdings, seven strategies,
one run of each. Times vary by machine.

**Identical tests are calculated once.** The key is a hash of the returns, weights and settings,
so a result can never be out of date. It leaves out amounts: people with the same mix share a
test, and each still gets their own trades and costs.

**A full queue says so.** After 20 unfinished tests, new ones get a 503 and a time to retry. A
long silent wait would only make people press the button again.

**No Redis or Celery yet.** One web process with local workers meets the need and has nothing
extra to run or pay for. Several web servers would need a shared queue. That change would stay
inside `jobs.py`.

**Lower risk has to be shown twice.** The estimate for the exact trades uses the same prices the
target was built from, so it flatters the target. The walk-forward figure uses only later prices,
but describes the full target. "Worth it for lower risk" needs both to fall by a tenth.

**The look is set in one file.** Colours, type and spacing are in `.streamlit/config.toml`, with
almost no custom CSS to break on an upgrade. The font (Anek Latin, SIL Open Font License) is
served by the app, so opening it tells no font service about the visitor.

**The broker connection reads once and leaves.** Zerodha's token could also place orders, so it
is used for one request and then cancelled, even if that request fails. It is never saved or
logged. Each login carries a random value that is accepted once, so a link made by someone else
cannot load their account. The button appears only on the user's own computer: the keys belong to
one person, and a public site should not ask strangers to log in to their broker.

**Logs and metrics never hold amounts.** Each request has an ID, repeated in the reply and in
every log line written while answering it. `/metrics` counts requests, shared tests and where
prices came from, without tickers. A log line does name a ticker when no provider has it.

## Rules the tests protect

- Holdings, cash and fees after trading add up to the money before it, for random targets
- No plan sells more than is held or spends more than is available
- Risk shares add up to 100%
- A foreign share that does not move still gains when its currency does
- Every page keeps working when all price sources are off
- A worker gives the same answer as a direct call on one core
- Identical work runs once, a crashed worker is replaced, and none outlives the app

## Known limits

- Jobs and shared results live in one process. With `uvicorn --workers 2`, a job started in one
  process cannot be read from the other, and a restart forgets them
- Rounding depends on how many cores the maths libraries use. On the demo this moved one Sharpe
  ratio by 0.001 and no verdict. Workers always use one core, so their results are repeatable
- Each worker uses about 225 MB. `PORTOPT_WORKERS=0` uses a thread instead on small machines
- One process and an on-disk cache. Several servers would need a shared cache, and the pause
  after repeated provider failures is counted separately in each process
- The API has no sign-in or rate limit
- A page load that needs the full test takes several seconds, or longer when others are waiting
