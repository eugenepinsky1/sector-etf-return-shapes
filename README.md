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
    python sector_shapes.py data output
    mkdir tables
    python make_tables.py output tables

The first script writes all figures, `results.json` and `shape_measures.csv` to `output`.
It takes several minutes. The second writes the LaTeX tables. Random seeds are fixed.
See `data/README.md` for the input files, which are not included.

## Contents

| Path | Contents |
|---|---|
| `sector_shapes.py` | All estimates, tests, tree distances and figures |
| `make_tables.py` | LaTeX tables of the paper |
| `results/shape_measures.csv` | All shape measures by year and ticker |
| `results/results.json` | Every other number reported in the paper |
| `figures/` | Figures of the paper |

## Contact

Eugene Pinsky, Department of Computer Science, Metropolitan College, Boston University
(epinsky@bu.edu)
