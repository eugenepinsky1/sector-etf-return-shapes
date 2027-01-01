"""Download daily prices of SPY and nine sector ETFs from Yahoo Finance into DATA_DIR.

Usage: python download_data.py [DATA_DIR]      (default: data)
Also packs the ten files into DATA_DIR.zip.
"""
import os, shutil, sys
import yfinance as yf

TICKERS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
START, END = "1998-12-22", "2027-01-01"              # END is exclusive
FIRST_DAY, LAST_DAY = "1998-12-22", "2026-12-31"     # first and last trading day expected

out = (sys.argv[1] if len(sys.argv) > 1 else "data").rstrip("/\\")
os.makedirs(out, exist_ok=True)
sizes = set()
for t in TICKERS:
    d = yf.Ticker(t).history(start=START, end=END, auto_adjust=False, actions=False)
    if d.empty:
        sys.exit(f"No data returned for {t}; try again later.")
    d.index = d.index.tz_localize(None).normalize()
    d.index.name = "Date"
    first, last = str(d.index[0].date()), str(d.index[-1].date())
    if (first, last) != (FIRST_DAY, LAST_DAY):
        sys.exit(f"{t} runs from {first} to {last}, expected {FIRST_DAY} to {LAST_DAY}; try again later.")
    if d[COLUMNS].isna().any().any():
        sys.exit(f"{t} has missing prices; try again later.")
    d[COLUMNS].to_csv(os.path.join(out, t + ".csv"))
    sizes.add(len(d))
    print(t, len(d), "days,", first, "to", last)
if len(sizes) != 1:
    sys.exit("The files have different numbers of days; try again later.")
print("Done. Packed into", shutil.make_archive(out, "zip", out))
