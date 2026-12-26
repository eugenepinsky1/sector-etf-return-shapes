"""Simulation study: how often do the shape measures and tree distances detect a planted change between two years?

Usage: python simulation.py DATA_DIR OUT_DIR [REPS]
Run sector_shapes.py first: the standard errors used as units are read from OUT_DIR/results.json.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "sector_shapes.py")).read()
from numba import njit
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import pdist, squareform
BLOCK = 10
for a, b in (("def mad(X):", "def classical(X):"), ("def blocks(n, b, rng):", "def years("), ("def shape_tree(P, me):", "def balance(W):"), ("@njit\ndef _best", "NF = 60")):
    exec(src[src.index(a):src.index(b)])            # same estimators, trees and distances as the main analysis

DATA, OUT = sys.argv[1:3]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 300
SEC = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
NB = 20                                             # same-year resample pairs per year
r_ = json.load(open(os.path.join(OUT, "results.json"))); SE = dict(mad=np.array(r_["mad"]["se"]), lmom=np.array(r_["lmom"]["se"])); FN = dict(mad=mad, lmom=lmom)
px = pd.DataFrame({t: pd.read_csv(os.path.join(DATA, t + ".csv"), index_col=0)["Adj Close"] for t in SEC}).dropna().pct_change().loc["1999":]
z = px.rank() / (len(px) + 1); R0 = np.corrcoef(norm.ppf(z.values).T)   # normal-scores correlation, whole sample

# marginals: x = z exp(h z^2 / 2), heavier tails for larger h; h chosen to give a target K
GRID = norm.ppf((np.arange(200000) + .5) / 200000)
def K_of(h):
    y = np.abs(GRID * np.exp(h * GRID ** 2 / 2)); m = np.median(y); return np.abs(y - m).mean() / y.mean()
def h_of(K): return brentq(lambda h: K_of(h) - K, 0, .6)
BASE = .625; H = {d: h_of(BASE + d) for d in (0, .03, .06, .09, .12)}
def sample(n, h, R, rng):
    x = rng.multivariate_normal(np.zeros(9), R, size=n, method="cholesky"); return x * np.exp(np.asarray(h) * x ** 2 / 2)

def heavy(which, d): h = np.full(9, H[0]); h[list(which)] = H[d]; return h
G1, G2 = (0, 3, 8), (1, 6, 7)                       # two disjoint groups of three sectors
SW = np.arange(9); SW[[1, 6, 7, 0, 3, 8]] = [0, 3, 8, 1, 6, 7]   # exchanges the two groups
mix = lambda w: (1 - w) * R0 + w * R0[np.ix_(SW, SW)]
CELLS = []
for d in (0, .03, .06, .09, .12): CELLS.append(("common", d, 252, heavy((), 0), heavy(range(9), d), R0, R0))
for d in (.03, .06, .09, .12): CELLS.append(("groups", d, 252, heavy((), 0), heavy(G1, d), R0, R0))
for d in (.03, .06, .09, .12): CELLS.append(("exchange", d, 252, heavy(G1, d), heavy(G2, d), R0, R0))
for n in (504, 1260, 2520): CELLS.append(("groups_n", .06, n, heavy((), 0), heavy(G1, .06), R0, R0))
for n in (504, 1260, 2520): CELLS.append(("null_n", 0, n, heavy((), 0), heavy((), 0), R0, R0))
for w in (0, .1, .2, .3, .4): CELLS.append(("level", w, 252, heavy((), 0), heavy((), 0), R0, (1 - w) * R0 + w))
for w in (.25, .5, .75, 1.0): CELLS.append(("rearranged", w, 252, heavy((), 0), heavy((), 0), R0, mix(w)))

def one(args):
    c, seed = args; name, s, n, ha, hb, Ra, Rb = CELLS[c]; rng = np.random.default_rng([2026, c, seed])
    X = [sample(n, ha, Ra, rng), sample(n, hb, Rb, rng)]; out = {}
    ix = [blocks(n, 2 * NB, rng) for _ in X]
    if name in ("level", "rearranged"): kinds = ("comove",)
    else: kinds = ("mad", "lmom")
    for k in kinds:
        if k == "comove":
            f = lambda x: comove_tree(x, "average"); T = [f(x) for x in X]; Bt = [[f(x[i]) for i in j] for x, j in zip(X, ix)]
        else:
            se = SE[k] * np.sqrt(252 / n)
            P = [FN[k](x.T) / se for x in X]; Pb = [FN[k](np.moveaxis(x[j], 1, 2)) / se for x, j in zip(X, ix)]
            T = [shape_tree(p, "ward") for p in P]; Bt = [[shape_tree(q, "ward") for q in pb] for pb in Pb]
            ix2 = [blocks(n, 400, rng) for _ in X]      # distance between the points themselves, against centred errors
            Er = [FN[k](np.moveaxis(x[j], 1, 2)) / se for x, j in zip(X, ix2)]; Er = [e - e.mean(0) for e in Er]
            D = np.sqrt(((P[0] - P[1]) ** 2).sum(-1).mean()); N = np.sqrt(((Er[0] - Er[1]) ** 2).sum(-1).mean(-1)); out[k, "points"] = bool(D > np.quantile(N, .95))
        d = dists(T[0], T[1], False); F = np.array([dists(b[2 * i], b[2 * i + 1], False) for b in Bt for i in range(NB)]); q = np.quantile(F, .95, axis=0)
        for j, nm in enumerate(("height", "gw", "label")): out[k, nm] = bool(d[j] > q[j])
    return c, out

if __name__ == "__main__":
    t0 = time.time(); jobs = [(c, r) for r in range(REPS) for c in range(len(CELLS))]; cnt = {}
    with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as ex:
        for i, (c, o) in enumerate(ex.map(one, jobs, chunksize=4)):
            for (k, nm), v in o.items(): cnt.setdefault((c, k, nm), []).append(v)
            if (i + 1) % (20 * len(CELLS)) == 0: print((i + 1) // len(CELLS), "of", REPS, round(time.time() - t0), "s", flush=True)
    d = pd.DataFrame([(CELLS[c][0], CELLS[c][1], CELLS[c][2], k, nm, np.mean(v), len(v)) for (c, k, nm), v in cnt.items()], columns="scenario strength n measure statistic rate reps".split())
    d.to_csv(os.path.join(OUT, "simulation.csv"), index=False)
    json.dump(dict(h={str(k): v for k, v in H.items()}, base=BASE, meancorr=float(R0[np.triu_indices(9, 1)].mean()), reps=REPS, nb=NB), open(os.path.join(OUT, "simulation_setup.json"), "w"), indent=1); print("finished", round(time.time() - t0), "s")
