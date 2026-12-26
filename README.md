# Shapes of sector ETF return distributions, 1999-2026

Code and results for the paper

> E. Pinsky, "Do Sector Returns Change Shape? Mean Absolute Deviation and L-Moment
> Measures, Dendrograms, and Gromov-Wasserstein Distances for Sector ETFs, 1999-2026"
> (manuscript).

The code computes MAD skewness and kurtosis (G, K) and L-moment ratios of daily returns
for nine sector ETFs and SPY in each year. It builds yearly dendrograms from return shapes
and from correlations, compares them by balance indices, height profiles and
Gromov-Wasserstein distances against a bootstrap noise level, and separates overnight,
daytime and volatility effects.

## Run

    pip install -r requirements.txt
    python download_data.py data
    python sector_shapes.py data output
    mkdir tables
    python make_tables.py output tables

`download_data.py` gets the prices from Yahoo Finance. `sector_shapes.py` writes all figures,
`results.json` and `shape_measures.csv` to `output` and takes several minutes. `make_tables.py`
writes the LaTeX tables. Random seeds are fixed.

## Data

Daily prices come from [Yahoo Finance](https://finance.yahoo.com) through the
[`yfinance`](https://github.com/ranaroussi/yfinance) package. The paper uses a download of
24 December 2026. The price files are not included; see `data/README.md`.

## Contents

| Path | Contents |
|---|---|
| `download_data.py` | Downloads the input prices |
| `sector_shapes.py` | All estimates, tests, tree distances and figures |
| `make_tables.py` | LaTeX tables of the paper |
| `results/shape_measures.csv` | All shape measures by year and ticker |
| `results/results.json` | Every other number reported in the paper |
| `figures/` | Figures of the paper |

## License

MIT, see `LICENSE`. The license covers the code, not the price data.

## Contact

Eugene Pinsky, Department of Computer Science, Metropolitan College, Boston University
(epinsky@bu.edu)
