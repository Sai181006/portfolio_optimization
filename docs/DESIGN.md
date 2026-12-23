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
  P["Valued portfolio<br/>portfolio.py"]
  M["Calculations<br/>exposure, scenarios, optimize,<br/>strategies, backtest, verdict"]
  subgraph Data
    H["Holdings and CSV files<br/>holdings.py"]
    X["Currency conversion<br/>currency.py"]
    F["Fallback and cache<br/>data.py"]
    S["Tiingo, Yahoo Finance<br/>sources.py"]
  end
  W --> K & R & D
  A --> K & R & D
  C --> K
  K & R & D --> P
  K & R & D --> M
  P --> H & X & F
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

**Nothing about the user is stored.** No accounts or database. Holdings live in memory and can
be downloaded as a file. The price cache on disk holds tickers and prices only.

## Rules the tests protect

- Holdings, cash and fees after trading add up to the money before it, for random targets
- No plan sells more than is held or spends more than is available
- Risk shares add up to 100%
- A foreign share that does not move still gains when its currency does
- Every page keeps working when all price sources are off

## Known limits

- One process and an on-disk cache. Several servers would need a shared cache, and the pause
  after repeated provider failures is counted separately in each process
- The API has no sign-in or rate limit
- A page load that needs the full test takes several seconds
