import portopt.data as d
from portopt import decision, exposure, portfolio, sample

lots = sample.paper_lots(d.fetch_prices)


def show(tag):
    h = portfolio.build(lots, "INR")
    v = decision.compare(h, 0.06, 0.35, 12).verdict
    print(
        "RAW",
        tag,
        h.today,
        round(h.total),
        "vol",
        round(exposure.volatility(h.returns, h.weights), 4),
        "GOLD vol",
        round(h.returns["GOLDBEES.NS"].std() * 252**0.5, 3),
        "bench vol",
        round(h.benchmark_returns.std() * 252**0.5, 3),
    )
    print("RAW", v[["Sharpe", "Verdict"]].to_dict())
    print("RAW notes", h.notes)


show("new")
d._repair = lambda p: p
d.repair_notes = lambda r, t: []
show("old")
