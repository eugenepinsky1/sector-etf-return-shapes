# Input data

Price files are not included. Run `python download_data.py data` in the main folder to get
them from Yahoo Finance, or put one CSV file per ticker in this folder, named
`SPY.csv`, `XLB.csv`, `XLE.csv`, `XLF.csv`, `XLI.csv`, `XLK.csv`, `XLP.csv`,
`XLU.csv`, `XLV.csv` and `XLY.csv`.

Each file needs these columns, with one row per trading day:

    Date,Open,High,Low,Close,Adj Close,Volume

The paper uses 22 December 1998 to 31 December 2026 (downloaded on 1 January 2027). Adjusted closes are revised
when dividends are paid, so files downloaded later can give slightly different numbers.
