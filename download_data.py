"""Download daily prices of SPY and nine sector ETFs from Yahoo Finance into DATA_DIR.

Usage: python download_data.py [DATA_DIR]      (default: data)
"""
import os, sys
import yfinance as yf

TICKERS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
START, END = "1998-12-22", "2026-12-24"              # END is exclusive: last day is 23 December 2026

out = sys.argv[1] if len(sys.argv) > 1 else "data"
os.makedirs(out, exist_ok=True)
for t in TICKERS:
    d = yf.Ticker(t).history(start=START, end=END, auto_adjust=False, actions=False)
    if d.empty:
        sys.exit(f"No data returned for {t}; try again later.")
    d.index = d.index.tz_localize(None).normalize()
    d.index.name = "Date"
    d[COLUMNS].to_csv(os.path.join(out, t + ".csv"))
    print(t, len(d), "days,", d.index[0].date(), "to", d.index[-1].date())
