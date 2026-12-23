import yfinance as yf, pandas as pd
from datetime import date
from portopt import sources, sample, currency
names=list(dict.fromkeys(n for n,_,_ in sample.PAPER))+["AAPL","NIFTYBEES.NS","USDINR=X","TCS.NS","^NSEI"]
for n in names:
    h=yf.Ticker(n).history(start="2026-12-10",end=date.today().isoformat(),auto_adjust=True)["Close"]
    print("RAW",n,[(f"{d:%d}",None if v!=v else round(v,2)) for d,v in h.items()])
for n in ("GOLDBEES.NS","NIFTYBEES.NS"):
    h=yf.Ticker(n).history(start="2019-12-12",end="2020-01-03",auto_adjust=False); print("RAW19",n,[(f"{d:%m-%d}",round(v,3)) for d,v in h["Close"].items()], h["Stock Splits"][h["Stock Splits"]!=0].to_dict())
    r=yf.Ticker(n).history(start="2019-12-12",end="2020-01-03",auto_adjust=True,repair=True)["Close"] if False else None
