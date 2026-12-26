"""Shapes of sector ETF return distributions: all numbers, tables and figures of the paper.

Usage: python sector_shapes.py DATA_DIR OUT_DIR
DATA_DIR holds one CSV per ticker (Date, Open, High, Low, Close, Adj Close, Volume).
Needs numpy, pandas, scipy, matplotlib and numba.
"""
import json, os, sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit
from scipy.cluster.hierarchy import linkage, cophenet, dendrogram, fcluster
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import minimize
from scipy.stats import spearmanr, norm, binomtest
warnings.filterwarnings("ignore")

DATA, OUT = (globals().get("ARGS") or sys.argv[1:3])
os.makedirs(OUT, exist_ok=True)
SEC = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
T = ["SPY"] + SEC
YRS = np.arange(1999, 2027); NY = len(YRS); IU = np.triu_indices(NY, 1)
BLOCK, B = 10, 2000
ETF = {"SPY": ("#000000", "*"), "XLB": ("#0072B2", "o"), "XLE": ("#D55E00", "s"), "XLF": ("#009E73", "^"),
       "XLI": ("#CC79A7", "v"), "XLK": ("#56B4E9", "D"), "XLP": ("#E69F00", "P"), "XLV": ("#7F3C8D", "X"),
       "XLU": ("#6B4423", "<"), "XLY": ("#A3B800", ">")}
RES = {}

# ------------------------------------------------------------------ data
raw = {t: pd.read_csv(os.path.join(DATA, t + ".csv"), index_col=0, parse_dates=True) for t in T}
col = lambda c: pd.DataFrame({t: raw[t][c] for t in T}).dropna()
full_all = col("Adj Close").pct_change()
day_all = col("Close") / col("Open") - 1
night_all = (1 + full_all) / (1 + day_all) - 1
cut = lambda x: x.loc["1999":]
FULL, DAY, NIGHT = cut(full_all), cut(day_all), cut(night_all)
RES["n_days"] = int(len(FULL)); RES["last"] = str(FULL.index[-1].date())
RES["n_year_min"], RES["n_year_max"] = [int(f(FULL.groupby(FULL.index.year).size())) for f in (min, max)]
stale = (col("Open") == col("Close").shift()).loc["1999":][SEC].groupby(lambda d: d.year).mean().mean(axis=1)
RES["stale_open"] = {str(y): float(stale[y]) for y in (1999, 2004, 2026)}

# ------------------------------------------------------------- estimators
def mad(X):
    X = np.sort(X, axis=-1); n = X.shape[-1]; h = n // 2
    M = np.median(X, -1); L, R = X[..., :h], X[..., -h:]
    H = np.abs(X - M[..., None]).mean(-1)
    HL = np.abs(L - np.median(L, -1)[..., None]).mean(-1); HR = np.abs(R - np.median(R, -1)[..., None]).mean(-1)
    return np.stack([(X.mean(-1) - M) / H, (HL + HR) / (2 * H)], -1)

def lmom(X):
    X = np.sort(X, axis=-1); n = X.shape[-1]; j = np.arange(1, n + 1.0)
    b0 = X.mean(-1); b1 = (X * (j - 1) / (n - 1)).mean(-1)
    b2 = (X * (j - 1) * (j - 2) / ((n - 1) * (n - 2))).mean(-1)
    b3 = (X * (j - 1) * (j - 2) * (j - 3) / ((n - 1) * (n - 2) * (n - 3))).mean(-1)
    l2 = 2 * b1 - b0
    return np.stack([(6 * b2 - 6 * b1 + b0) / l2, (20 * b3 - 30 * b2 + 12 * b1 - b0) / l2], -1)

def classical(X):
    Y = X - X.mean(-1, keepdims=True); s = (Y ** 2).mean(-1)
    return np.stack([(Y ** 3).mean(-1) / s ** 1.5, (Y ** 4).mean(-1) / s ** 2 - 3], -1)

def blocks(n, b, rng):
    k = int(np.ceil(n / BLOCK))
    return ((rng.integers(0, n, (b, k))[:, :, None] + np.arange(BLOCK)) % n).reshape(b, -1)[:, :n]

def years(R, keys=None):
    keys = R.index.year if keys is None else keys
    return [(k, d.values) for k, d in R.groupby(keys)]

def estimate(R, fn, b=B, seed=2026, keys=None):
    """Estimates (periods, funds, 2) and joint circular-block bootstrap replicates (periods, b, funds, 2)."""
    rng = np.random.default_rng(seed); A, E = [], []
    for _, X in years(R, keys):
        A.append(fn(X.T)); E.append(fn(np.moveaxis(X[blocks(len(X), b, rng)], 1, 2)))
    return np.array(A), np.array(E)

rms_spread = lambda z: np.sqrt(((z - z.mean(-2, keepdims=True)) ** 2).sum(-1).mean(-1))
def bh(p, q=0.05):
    o = np.sort(p); ok = np.where(o <= q * np.arange(1, len(o) + 1) / len(o))[0]
    return int(ok[-1] + 1) if len(ok) else 0
def i2(m, s):
    w = 1 / s ** 2; mu = (w * m).sum() / w.sum(); Q = (w * (m - mu) ** 2).sum()
    return float(Q), float(max(0, 1 - (len(m) - 1) / Q))

def analyse(R, fn, scaled=True, pairs=True, b=B, keys=None):
    A, E = estimate(R, fn, b, keys=keys); a, e = A[:, 1:], E[:, :, 1:]
    se = e.std(1).mean((0, 1)); s = se if scaled else np.ones(2)
    err = (e - e.mean(1, keepdims=True)) / s; z = a / s; n = len(a)
    sp, ns = rms_spread(z), rms_spread(err)
    p = (1 + (ns >= sp[:, None]).sum(1)) / (b + 1)
    out = dict(A=A, E=E, se=se, z=z, zb=e / s, spread=sp, noise=ns, p=p, m=a.mean(1), sm=e.mean(2).std(1))
    if pairs:
        D = np.zeros((n, n)); pv = []; sk = []
        for i, j in zip(*np.triu_indices(n, 1)):
            d2 = ((z[i] - z[j]) ** 2).mean(0); D[i, j] = D[j, i] = np.sqrt(d2.sum()); sk.append(d2[0] / d2.sum())
            pv.append((1 + (np.sqrt(((err[i] - err[j]) ** 2).sum(-1).mean(-1)) >= D[i, j]).sum()) / (b + 1))
        out.update(D=D, pv=np.array(pv), skew_share=float(np.mean(sk)))
    return out

M, L, C = analyse(FULL, mad), analyse(FULL, lmom), analyse(FULL, classical)
I = {int(y): i for i, y in enumerate(YRS)}

def tree_of_years(o):
    W = linkage(pdist(o["z"].reshape(len(o["z"]), -1)) / 3, "ward"); g = fcluster(W, 2, "maxclust")
    return W, g == g[I[2008]]
def drop_one(fn, A):
    out = []
    for i, (_, X) in enumerate(years(FULL)):
        x = X.T[1:]; k = np.abs(x).argmax(1); out.append(fn(np.array([np.delete(v, j) for v, j in zip(x, k)])) - A[i, 1:])
    d = np.abs(np.array(out)) / A[:, 1:].std((0, 1)); return d.max((0, 1)), np.median(d, (0, 1))
for nm, o, fn in (("mad", M, mad), ("lmom", L, lmom), ("classical", C, classical)):
    W, g = tree_of_years(o); o["W"], o["heavy"] = W, g; mx, md = drop_one(fn, o["A"]); a = o["A"][:, 1:]
    RES[nm] = dict(se=o["se"].tolist(), skew=[a[..., 0].min(), a[..., 0].max()], kurt=[a[..., 1].min(), a[..., 1].max()],
        kbar=[o["m"][:, 1].min(), o["m"][:, 1].max()], kbar_years=[int(YRS[o["m"][:, 1].argmin()]), int(YRS[o["m"][:, 1].argmax()])],
        I2=[i2(o["m"][:, k], o["sm"][:, k]) for k in (0, 1)], within=[int(y) for y in YRS[o["p"] < .05]], within_bh=bh(o["p"]),
        pairs05=float((o["pv"] < .05).mean()), pairs_bh=bh(o["pv"]), skew_share=o["skew_share"], heavy=[int(y) for y in YRS[g]],
        heavy_k=float(o["m"][g, 1].mean()), other_k=float(o["m"][~g, 1].mean()), drop_max=mx.tolist(), drop_med=md.tolist(),
        spy_above=int((o["A"][:, 0, 1] > o["m"][:, 1]).sum()), least=[int(y) for y in YRS[np.argsort(o["spread"])[:3]]],
        top=[(int(YRS[i]), float(o["m"][i, 1])) for i in np.argsort(-o["m"][:, 1])[:5]])
    rng = np.random.default_rng(5); err = o["zb"] - o["zb"].mean(1, keepdims=True); hit = np.zeros(NY)
    for _ in range(1000):
        X = (o["z"] + err[np.arange(NY), rng.integers(0, B, NY)]).reshape(NY, -1); c = fcluster(linkage(pdist(X), "ward"), 2, "maxclust")
        hit += c == np.bincount(c[[I[2008], I[2009], I[2010]]]).argmax()
    RES[nm]["stability"] = {int(y): float(h / 1000) for y, h in zip(YRS, hit)}
    un = analyse(FULL, fn, scaled=False); wu, gu = tree_of_years(un)
    RES[nm]["unscaled"] = dict(skew_share=un["skew_share"], pairs_bh=bh(un["pv"]), heavy_n=int(gu.sum()))
def agree(a, b): return dict(skew=float(spearmanr(a["A"][:, 1:, 0].ravel(), b["A"][:, 1:, 0].ravel())[0]), kurt=float(spearmanr(a["A"][:, 1:, 1].ravel(), b["A"][:, 1:, 1].ravel())[0]),
    skew_year=float(spearmanr(a["m"][:, 0], b["m"][:, 0])[0]), kurt_year=float(spearmanr(a["m"][:, 1], b["m"][:, 1])[0]), same_group=int((a["heavy"] == b["heavy"]).sum()), differ=[int(y) for y in YRS[a["heavy"] != b["heavy"]]])
RES["mad_lmom"], RES["mad_classical"], RES["lmom_classical"] = agree(M, L), agree(M, C), agree(L, C)

# --------------------------------------------------- drivers of kurtosis
ab = FULL[SEC].abs(); yr = FULL.index.year
vol = np.array([ab[yr == y].values.mean() for y in YRS])
cor = np.array([np.corrcoef(FULL[SEC][yr == y].values.T)[np.triu_indices(9, 1)].mean() for y in YRS])
vv = np.array([(lambda m: (m.std() / m.mean()).mean())(ab[yr == y].groupby(ab[yr == y].index.month).mean()) for y in YRS])
RES["drivers"] = {k: [float(v) for v in spearmanr(M["m"][:, 1], x)] for k, x in (("level", vol), ("corr", cor), ("within", vv))}

# ----------------------------------------------------------------- trees
def shape_tree(P, me):
    W = linkage(pdist(P), me); return W, W[::-1, 2].copy(), squareform(cophenet(W))
def comove_tree(X, me):
    d = np.sqrt(np.clip(2 * (1 - np.corrcoef(X.T)), 0, None)); np.fill_diagonal(d, 0)
    W = linkage(squareform(d, checks=False), me); return W, W[::-1, 2].copy(), squareform(cophenet(W))
def balance(W):
    n = len(W) + 1; sz = np.r_[np.ones(n), W[:, 3]]
    return sum(abs(sz[int(a)] - sz[int(b)]) for a, b in W[:, :2]) / ((n - 1) * (n - 2) / 2), W[:, 3].sum() / (n * (n + 1) / 2 - 1)
@njit
def _best(A, B):
    """Smallest sum over pairs of (A[i,j]-B[s(i),s(j)])^2 over permutations s, by branch and bound; exact."""
    n = len(A); s = np.arange(n); best = s.copy(); bv = 0.0
    for i in range(n):
        for j in range(i): bv += (A[i, j] - B[i, j]) ** 2
    imp = True                                        # pairwise exchanges give a good first bound
    while imp:
        imp = False
        for a in range(n):
            for b in range(a):
                s[a], s[b] = s[b], s[a]; v = 0.0
                for i in range(n):
                    for j in range(i): v += (A[i, j] - B[s[i], s[j]]) ** 2
                if v < bv - 1e-12: bv = v; best[:] = s; imp = True
                else: s[a], s[b] = s[b], s[a]
    cur = np.full(n, -1); used = np.zeros(n, np.bool_); cost = np.zeros(n + 1); k = 0
    while k >= 0:
        c = cur[k]
        if c >= 0: used[c] = False
        c += 1; go = False
        while c < n:
            if not used[c]:
                v = cost[k]
                for j in range(k): v += (A[k, j] - B[c, cur[j]]) ** 2
                if v < bv - 1e-12: go = True; break
            c += 1
        if not go: cur[k] = -1; k -= 1; continue
        cur[k] = c; used[c] = True; cost[k + 1] = v
        if k == n - 1: bv = v; best[:] = cur
        else: k += 1; cur[k] = -1
    return bv, best
def gw(C1, C2, plan=False):
    """Gromov-Wasserstein distance of two ultrametrics with equal leaf masses: attained at a renaming of leaves."""
    v, s = _best(C1, C2); d = 0.5 * np.sqrt(2 * v) / len(C1); return (d, s) if plan else d
def dists(u, v, nrm):
    a, b = (u[1][0], v[1][0]) if nrm else (1, 1)
    return np.array([np.abs(u[1] / a - v[1] / b).mean(), gw(u[2] / a, v[2] / b), 0.5 * np.sqrt(((u[2] / a - v[2] / b) ** 2).mean())])
NF = 60                                              # same-year resample pairs per year
XS = [X[:, 1:] for _, X in years(FULL)]; rng = np.random.default_rng(11)
IX = [blocks(len(X), 2 * NF, rng) for X in XS]; POOL = np.vstack(XS); TREES = {}
def surrogate(rng):                                  # 28 "years" drawn from one common law
    n = len(POOL); out = []
    for X in XS:
        k = int(np.ceil(len(X) / BLOCK)); s = rng.integers(0, n, k); out.append(POOL[((s[:, None] + np.arange(BLOCK)) % n).ravel()[:len(X)]])
    return out
def builder(kind, me):
    if kind == "mad": return lambda X: shape_tree(mad(X.T) / M["se"], me)
    if kind == "lmom": return lambda X: shape_tree(lmom(X.T) / L["se"], me)
    return lambda X: comove_tree(X, me)
rows = []
for kind in ("mad", "lmom", "comove"):
    for me in ("ward", "average", "single"):
        f = builder(kind, me); tr = [f(X) for X in XS]; bt = [[f(X[i]) for i in ix] for X, ix in zip(XS, IX)]
        bal = np.array([balance(t[0]) for t in tr]); balb = np.array([[balance(t[0]) for t in b] for b in bt])
        rec = dict(kind=kind, linkage=me, colless=[float(bal[:, 0].min()), float(bal[:, 0].max())], colless_sd=float(bal[:, 0].std()), colless_noise=float(balb[..., 0].std(1).mean()),
                   sackin_sd=float(bal[:, 1].std()), sackin_noise=float(balb[..., 1].std(1).mean()))
        sur = []                                     # whole procedure on data with no change between years
        if me != "single":
            srng = np.random.default_rng(77)
            for _ in range(3):
                Y = surrogate(srng); st = [f(X) for X in Y]; sb = [[f(X[i]) for i in blocks(len(X), 2 * 20, srng)] for X in Y]
                fl = np.array([dists(b[2 * k], b[2 * k + 1], False) for b in sb for k in range(20)]); qs = np.quantile(fl, .95, axis=0)
                sur.append((np.array([dists(st[i], st[j], False) for i, j in zip(*IU)]) > qs).mean(0))
        co = np.array([squareform(t[2], checks=False) for t in tr]); rec["cophenetic_r"] = float(np.corrcoef(co)[IU].mean())
        for nrm in (False, True):
            D = np.array([dists(tr[i], tr[j], nrm) for i, j in zip(*IU)])
            F = np.array([[dists(b[2 * k], b[2 * k + 1], nrm) for k in range(NF)] for b in bt]); q = np.quantile(F.reshape(-1, 3), .95, axis=0)
            rec["scaled" if nrm else "raw"] = dict(between=np.median(D, 0).tolist(), noise=np.median(F.reshape(-1, 3), 0).tolist(), q95=q.tolist(), above=(D > q).mean(0).tolist())
            if sur and not nrm: rec["surrogate_above"] = np.mean(sur, 0).tolist()
            TREES[kind, me, nrm] = dict(tr=tr, D=D, F=F, q=q)
        rows.append(rec); print(kind, me, "done", flush=True)
RES["trees"] = rows
# check of the inequalities d_GW <= d_C (all linkages) and the single-linkage bounds
viol = max(float((TREES[k][ "D"][:, 1] - TREES[k]["D"][:, 2]).max()) for k in TREES); RES["gw_minus_label_max"] = viol
ts = TREES["mad", "single", False]; mv = np.array([np.sqrt(((M["z"][i] - M["z"][j]) ** 2).sum(-1)).max() for i, j in zip(*IU)])
RES["single_bound"] = dict(max_ratio_label=float((ts["D"][:, 2] / mv).max()), max_ratio_height=float((ts["D"][:, 0] / (2 * mv)).max()))
sq = lambda v: squareform(v)
g = TREES["comove", "average", False]; GWc = sq(g["D"][:, 1]); far = np.unravel_index(np.triu(GWc).argmax(), GWc.shape); PAIR = (int(YRS[far[0]]), int(YRS[far[1]]))
order = np.argsort(-GWc.sum(1)); RES["comove_far"] = dict(pair=PAIR, gw=float(GWc[far]), mean_top=[(int(YRS[i]), float(GWc[i].sum() / 27)) for i in order[:6]])
RES["comove_root"] = {int(y): float(t[1][0]) for y, t in zip(YRS, g["tr"])}; RES["meancorr"] = {int(y): float(c) for y, c in zip(YRS, cor)}

# -------------------------------------------------------------- sessions
S = {"full": M, "day": analyse(DAY, mad), "night": analyse(NIGHT, mad)}; SL = {"day": analyse(DAY, lmom, pairs=False), "night": analyse(NIGHT, lmom, pairs=False)}
for nm in ("day", "night"):
    o = S[nm]; RES[nm] = dict(kbar=float(o["m"][:, 1].mean()), krange=[float(o["m"][:, 1].min()), float(o["m"][:, 1].max())], kyears=[int(YRS[o["m"][:, 1].argmin()]), int(YRS[o["m"][:, 1].argmax()])],
        gbar=float(o["m"][:, 0].mean()), I2=[i2(o["m"][:, k], o["sm"][:, k])[1] for k in (0, 1)], within=[int(y) for y in YRS[o["p"] < .05]], within_bh=bh(o["p"]), pairs_bh=bh(o["pv"]),
        size=float(np.mean([mean for mean in [np.abs(X[:, 1:] - np.median(X[:, 1:], 0)).mean() for _, X in years(DAY if nm == "day" else NIGHT)]])), t4=float(SL[nm]["m"][:, 1].mean()))
RES["full_k"] = float(M["m"][:, 1].mean())
RES["full_size"] = float(np.mean([np.abs(X[:, 1:] - np.median(X[:, 1:], 0)).mean() for _, X in years(FULL)]))
dk = S["night"]["m"][:, 1] - S["day"]["m"][:, 1]; dl = SL["night"]["m"][:, 1] - SL["day"]["m"][:, 1]
RES["night_minus_day"] = dict(mean=float(dk.mean()), years=int((dk > 0).sum()), sign_p=float(binomtest(int((dk > 0).sum()), NY).pvalue), mean_since2013=float(dk[YRS >= 2013].mean()), years_since2013=int((dk[YRS >= 2013] > 0).sum()),
    rho_k=[float(v) for v in spearmanr(S["night"]["m"][:, 1], S["day"]["m"][:, 1])], rho_g=[float(v) for v in spearmanr(S["night"]["m"][:, 0], S["day"]["m"][:, 0])], lmom_years=int((dl > 0).sum()), lmom_mean=float(dl.mean()))

# ------------------------------------------------ volatility adjustment
def ewma(R, lam):
    x = R.values ** 2; v = np.empty_like(x); v[0] = x[:21].mean(0)
    for t in range(1, len(x)): v[t] = lam * v[t - 1] + (1 - lam) * x[t - 1]
    return pd.DataFrame(R.values / np.sqrt(v), R.index, R.columns)
cen = lambda R, w: R / R.abs().rolling(w, center=True, min_periods=w // 2).mean()
clean = lambda R: R.iloc[1:]
VOL = {}; hv = M["heavy"]; sim = pd.DataFrame(np.random.default_rng(5).normal(size=(252 * 200, 10)), columns=T)
adj = {"raw": lambda R: R, "ew94": lambda R: ewma(R, .94), "ew90": lambda R: ewma(R, .90), "c21": lambda R: cen(R, 21), "c63": lambda R: cen(R, 63)}
for nm, f in adj.items():
    o = analyse(cut(f(clean(full_all))), mad, pairs=False, b=1000); k = o["m"][:, 1]; Q = i2(k, o["sm"][:, 1]); VOL[nm] = o
    ref = mad(f(sim).values.reshape(200, 252, 10).transpose(0, 2, 1))[..., 1].mean()
    RES.setdefault("vol", {})[nm] = dict(range=[float(k.min()), float(k.max())], years=[int(YRS[k.argmin()]), int(YRS[k.argmax()])], heavy=float(k[hv].mean()), other=float(k[~hv].mean()), Q=Q[0], I2=Q[1], ref=float(ref),
        k={int(y): float(v) for y, v in zip(YRS, k)}, rho_within=[float(v) for v in spearmanr(k, vv)], spy=int((o["A"][:, 0, 1] > k).sum()))
an = {nm: analyse(cut(ewma(clean(R), .94)), mad, pairs=False, b=500)["m"][:, 1] for nm, R in (("day", day_all), ("night", night_all))}
d = an["night"] - an["day"]; RES["vol_sessions"] = dict(day=float(an["day"].mean()), night=float(an["night"].mean()), years=int((d > 0).sum()))

# ------------------------------------------------------------ robustness
idx = FULL.index
for nm, k in (("6m", idx.year * 10 + (idx.month > 6)), ("3m", idx.year * 10 + idx.quarter)):
    o = analyse(FULL, mad, pairs=False, b=1000, keys=k); m = o["m"][:, 1]; kk = np.unique(k)
    RES[nm] = dict(windows=len(m), se=o["se"].tolist(), within=int((o["p"] < .05).sum()), krange=[float(m.min()), float(m.max())], argmax=int(kk[m.argmax()]), kmean=float(m.mean()))
lg = analyse(np.log1p(FULL), mad); RES["log"] = dict(g_shift=float((M["A"][..., 0] - lg["A"][..., 0]).mean()), k_max=float(np.abs(M["A"][..., 1] - lg["A"][..., 1]).max()), pairs_bh=bh(lg["pv"]), same=int((tree_of_years(lg)[1] == M["heavy"]).sum()))
bl = {}
for b_ in (1, 5, 20):
    BLOCK = b_; o = analyse(FULL, mad); bl[b_] = dict(se=o["se"].tolist(), within=[int(y) for y in YRS[o["p"] < .05]], pairs_bh=bh(o["pv"]))
BLOCK = 10; RES["block"] = bl
m75 = norm.ppf(.75); RES["K_normal"] = float(2 * np.exp(-m75 ** 2 / 2) - 1)
def Kmix(s, w):
    from scipy.optimize import brentq
    s, w = np.array(s, float), np.array(w, float); m = brentq(lambda x: (w * (2 * norm.cdf(x / s) - 1)).sum() - .5, 1e-6, 50); return float(2 * (w * s * np.exp(-m * m / (2 * s * s))).sum() / (w * s).sum() - 1)
RES["Kmix"] = {f"{r}_{w}": Kmix([1, r], [1 - w, w]) for r in (1, 2, 3, 4) for w in (.1, .25)}

# --------------------------------------------------------------- outputs
tidy = pd.DataFrame([(int(y), t, len(X), *M["A"][i, j], *L["A"][i, j], *C["A"][i, j], *S["day"]["A"][i, j], *S["night"]["A"][i, j]) for i, (y, X) in enumerate(years(FULL)) for j, t in enumerate(T)],
    columns="year ticker n_days G K tau3 tau4 skewness excess_kurtosis G_day K_day G_night K_night".split()); tidy.to_csv(os.path.join(OUT, "shape_measures.csv"), index=False)
json.dump(RES, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)

# --------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "axes.linewidth": .8, "font.family": "DejaVu Sans"})
def save(fig, name):
    p = os.path.join(OUT, name); fig.savefig(p)
    if globals().get("CHECK"): print(name); CHECK(fig, p, 7.2, 6.5)
    plt.close(fig)
letter = lambda a, s, dx=-.08, dy=1.04: a.text(dx, dy, s, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")
def maps(A, name, xl, yl, xlim, ylim, xt, yt, ref):
    fig, ax = plt.subplots(4, 7, figsize=(7, 5), sharex=True, sharey=True); fig.subplots_adjust(left=.075, right=.995, top=.96, bottom=.17, wspace=.08, hspace=.24)
    for a, y, v in zip(ax.flat, YRS, A):
        a.axvline(0, color="#ccc", lw=.6, zorder=0); a.axhline(ref, color="#ccc", lw=.6, ls="--", zorder=0)
        for t in SEC + ["SPY"]: a.scatter(*v[T.index(t)], marker=ETF[t][1], color=ETF[t][0], s=42 if t == "SPY" else 17, lw=0, label=t, zorder=4 if t == "SPY" else 3)
        a.set_title(str(y) + (" (to Dec 23)" if y == 2026 else ""), fontsize=8, pad=2); a.set_xlim(xlim); a.set_ylim(ylim); a.set_xticks(xt); a.set_yticks(yt); a.set_xticklabels([f"{x:g}".replace("-", "−") for x in xt])
    fig.supxlabel(xl, fontsize=9, y=.095); fig.supylabel(yl, fontsize=9, x=0); h, l = ax.flat[0].get_legend_handles_labels(); q = [9] + list(range(9))
    fig.legend([h[k] for k in q], [l[k] for k in q], loc="lower center", ncols=10, bbox_to_anchor=(.53, 0), handletextpad=.1, columnspacing=1.0); save(fig, name)
def lim(A, k, pad=.06): lo, hi = A[..., k].min(), A[..., k].max(); r = hi - lo; return lo - pad * r, hi + pad * r
maps(M["A"], "fig_maps_mad.png", "MAD skewness, G", "MAD kurtosis, K", (-.21, .21), (.535, .755), [-.15, 0, .15], [.55, .6, .65, .7, .75], RES["K_normal"])
maps(L["A"], "fig_maps_lmom.png", r"L-skewness, $\tau_3$", r"L-kurtosis, $\tau_4$", (-.15, .15), (.05, .39), [-.1, 0, .1], [.1, .2, .3], .1226)
for nm in ("day", "night"):
    A = S[nm]["A"]; maps(A, f"fig_maps_{nm}.png", "MAD skewness, G", "MAD kurtosis, K", (-.31, .31), (.51, .83), [-.2, 0, .2], [.55, .65, .75], RES["K_normal"])

gry = "#777777"; fig, ax = plt.subplots(3, 1, figsize=(7, 6.4), sharex=True); fig.subplots_adjust(hspace=.4, left=.1, right=.99, top=.94, bottom=.06)
for a, o, yl, ref in ((ax[0], M, "MAD kurtosis, K", RES["K_normal"]), (ax[1], L, r"L-kurtosis, $\tau_4$", .1226)):
    a.errorbar(YRS, o["m"][:, 1], yerr=1.96 * o["sm"][:, 1], fmt="o-", color=gry, ms=4, lw=1.2, elinewidth=1, label="Mean of nine sectors (95% interval)"); a.plot(YRS, o["A"][:, 0, 1], "*--", color="black", ms=6, lw=.8, label="SPY")
    a.axhline(ref, color=gry, lw=.8, ls=":", label="Normal distribution"); a.set_ylabel(yl)
ax[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncols=3); a = ax[2]; q95 = np.quantile(M["noise"], .95, axis=1); s_ = M["p"] < .05
a.fill_between(YRS, 0 * YRS, q95, color="#e2e2e2", lw=0, label="Range expected from noise alone (up to 95%)"); a.plot(YRS, M["spread"], "o-", color=gry, ms=4, lw=1.2, label="Observed spread")
a.plot(YRS[s_], M["spread"][s_], "D", mfc="white", mec="black", mew=1.4, ms=7, label="Above noise range"); a.set_ylim(0, 2.1); a.set_ylabel("Spread of sectors in\n(G, K), standard errors"); a.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncols=3)
a.set_xticks(range(1999, 2027, 3)); a.set_xlim(1998.3, 2026.7); [letter(x, l, -.1) for x, l in zip(ax, "abc")]; save(fig, "fig_by_year.png")

SHIFT = {}
def spaced(W, gap, name):
    """Copy of W for drawing only: heights moved as little as possible so that every merge lies at least `gap` above its children."""
    W = W.copy(); h = W[:, 2].copy(); n = len(W) + 1; con = []
    for k, (a, b) in enumerate(W[:, :2].astype(int)):
        for c in (a, b):
            g = np.zeros(len(h)); g[k] = 1
            if c >= n: g[c - n] = -1
            con.append(g)
    G = np.array(con); f = minimize(lambda x: ((x - h) ** 2).sum(), np.arange(1, len(h) + 1) * gap + h, jac=lambda x: 2 * (x - h), method="SLSQP", constraints=dict(type="ineq", fun=lambda x: G @ x - gap, jac=lambda x: G), options=dict(maxiter=500, ftol=1e-12))
    assert (G @ f.x - gap).min() > -1e-6; SHIFT[name] = max(SHIFT.get(name, 0), float(np.abs(f.x - h).max())); W[:, 2] = f.x; return W
def leaves(W, k, n):
    lv, st = [], [k]
    while st:
        v = st.pop(); lv.append(v) if v < n else st.extend([int(W[v - n, 0]), int(W[v - n, 1])])
    return lv
fig, ax = plt.subplots(2, 1, figsize=(7, 5.6)); fig.subplots_adjust(hspace=.42, left=.08, right=.99, top=.95, bottom=.08)
for a, o, tt, l in ((ax[0], M, "MAD: (G, K)", "a"), (ax[1], L, r"L-moments: ($\tau_3$, $\tau_4$)", "b")):
    W, hvy = o["W"], o["heavy"]
    W = spaced(W, .035 * W[-1, 2], "years"); dendrogram(W, labels=[str(y) for y in YRS], ax=a, link_color_func=lambda k: "black" if hvy[leaves(W, k, NY)].any() else "#9a9a9a", leaf_rotation=90, leaf_font_size=8)
    [c.set_linewidth(1.5) for c in a.collections]; a.set_title(tt); a.set_ylabel("Merge height"); a.spines["bottom"].set_visible(False); a.tick_params(axis="x", length=0); a.set_ylim(0, W[-1, 2] * 1.05); letter(a, l, -.08)
save(fig, "fig_tree_of_years.png")

def balls(a, W, names=True, s=62, lw=1.8, fs=8, gap=0, tag=""):
    if gap: W = spaced(W, gap, tag)
    dd = dendrogram(W, labels=SEC, ax=a, link_color_func=lambda k: "#555555", leaf_rotation=90, leaf_font_size=fs, no_labels=False); [c.set_linewidth(lw) for c in a.collections]
    a.scatter(5 + 10 * np.arange(9), np.zeros(9), s=s, c=[ETF[t][0] for t in dd["ivl"]], edgecolors="white", linewidths=.5, zorder=5, clip_on=False); a.tick_params(axis="x", length=0, pad=6 if names else 2); a.spines["bottom"].set_visible(False)
    if not names: a.set_xticks([])
    return dd
Y3 = (2019, 2020, 2026); fig, ax = plt.subplots(2, 3, figsize=(7, 4.8)); fig.subplots_adjust(left=.085, right=.995, top=.92, bottom=.09, hspace=.42, wspace=.12)
for r, me in enumerate(("ward", "single")):
    Ws = [TREES["mad", me, False]["tr"][I[y]][0] for y in Y3]
    for c, (y, W) in enumerate(zip(Y3, Ws)):
        a = ax[r, c]; top = max(w[-1, 2] for w in Ws) * 1.1; balls(a, W, gap=.055 * top, tag="example_" + me); a.set_ylim(0, top)
        if r == 0: a.set_title(str(y), pad=8)
        if c: a.set_yticklabels([])
        else: a.set_ylabel(("Ward" if r == 0 else "Single") + " linkage\nmerge height (std. errors)"); letter(a, "ab"[r], -.28, 1.06)
save(fig, "fig_example_trees.png")
def gallery(key, name, yl):
    tr = TREES[key]["tr"]; top = max(t[1][0] for t in tr) * 1.1; fig, ax = plt.subplots(4, 7, figsize=(7, 6.6)); fig.subplots_adjust(left=.075, right=.995, top=.965, bottom=.09, wspace=.1, hspace=.32)
    for i, (a, y, t) in enumerate(zip(ax.flat, YRS, tr)):
        balls(a, t[0], False, 20, 1.1, gap=.06 * top, tag=name); a.set_ylim(0, top); a.set_title(str(y), fontsize=8, pad=2)
        if i % 7: a.set_yticklabels([])
    h = [plt.Line2D([], [], marker="o", ls="", ms=5, color=ETF[t][0], label=t) for t in SEC]; fig.legend(handles=h, loc="lower center", ncols=9, bbox_to_anchor=(.53, 0), handletextpad=.1, columnspacing=1.2); fig.supylabel(yl, fontsize=9, x=0); save(fig, name)
gallery(("mad", "ward", False), "fig_gallery_shape.png", "Merge height (standard errors)"); gallery(("comove", "average", False), "fig_gallery_comove.png", "Merge height (correlation distance)")

fig, ax = plt.subplots(2, 2, figsize=(7, 6.0), gridspec_kw=dict(height_ratios=[1.35, 1])); fig.subplots_adjust(left=.09, right=.97, top=.95, bottom=.08, hspace=.3, wspace=.28)
for c, (key, tt) in enumerate(((("mad", "average", False), "Shape trees"), (("comove", "average", False), "Co-movement trees"))):
    t = TREES[key]; nf = np.median(t["F"][..., 1]); G = sq(t["D"][:, 1]) / nf; a = ax[0, c]; im = a.imshow(G, cmap="viridis", vmin=0, vmax=6, extent=(-.5, 27.5, 27.5, -.5)); k = range(1, 28, 5)
    a.set_xticks(k, YRS[list(k)]); a.set_yticks(k, YRS[list(k)]); a.set_title(tt); [s.set_visible(True) for s in a.spines.values()]; letter(a, "ab"[c], -.16); cb = fig.colorbar(im, ax=a, shrink=.8, pad=.03, extend="max"); cb.set_label("GW distance / median noise", fontsize=8)
    b_ = ax[1, c]; bins = np.linspace(0, 8, 41); b_.hist(t["F"][..., 1].ravel() / nf, bins, density=True, color="#cfcfcf", label="Same year, resampled"); b_.hist(t["D"][:, 1] / nf, bins, density=True, histtype="step", color="black", lw=1.5, label="Different years")
    b_.axvline(t["q"][1] / nf, color="black", lw=.9, ls=":", label="95% of noise"); b_.set_xlabel("GW distance / median noise"); b_.set_ylabel("Density"); letter(b_, "cd"[c], -.16)
ax[1, 1].legend(loc="upper right"); save(fig, "fig_gw.png")

ta, tb = [TREES["comove", "average", False]["tr"][I[y]] for y in PAIR]; dg, sg = gw(ta[2], tb[2], True); P = np.eye(9)[sg]; fig, ax = plt.subplots(1, 3, figsize=(7, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.05])); fig.subplots_adjust(left=.075, right=.97, top=.88, bottom=.17, wspace=.42)
top = max(ta[1][0], tb[1][0]) * 1.1; ords = []
for a, t, y, l in zip(ax, (ta, tb), PAIR, "ab"): dd = balls(a, t[0], fs=7, gap=.055 * top, tag="match"); ords.append([SEC.index(s) for s in dd["ivl"]]); a.set_ylim(0, top); a.set_title(str(y)); letter(a, l, -.26)
ax[0].set_ylabel("Merge height (corr. distance)"); a = ax[2]; a.imshow(P[np.ix_(*ords)], cmap="Greys", vmin=0, vmax=1); a.set_xticks(range(9), [SEC[i] for i in ords[1]], rotation=90); a.set_yticks(range(9), [SEC[i] for i in ords[0]])
a.set_xlabel(str(PAIR[1])); a.set_ylabel(str(PAIR[0])); a.set_title("Matching"); [s.set_visible(True) for s in a.spines.values()]; letter(a, "c", -.4); save(fig, "fig_gw_matching.png")
RES["pair_plan"] = dict(pair=PAIR, gw=float(dg), matches={SEC[i]: SEC[j] for i, j in enumerate(sg)}, label=float(.5 * np.sqrt(((ta[2] - tb[2]) ** 2).mean())))

fig, ax = plt.subplots(2, 1, figsize=(7, 4.4), sharex=True); fig.subplots_adjust(hspace=.18, left=.1, right=.99, top=.92, bottom=.08)
for a, k, yl in ((ax[0], 1, "MAD kurtosis, K"), (ax[1], 0, "MAD skewness, G")):
    for nm, c, mk, ls, dx, lb in (("night", "black", "o", "-", .12, "Overnight (close to open)"), ("day", "#8a8a8a", "s", "--", -.12, "Daytime (open to close)")): a.errorbar(YRS + dx, S[nm]["m"][:, k], yerr=1.96 * S[nm]["sm"][:, k], fmt=mk + ls, color=c, ms=4, lw=1.1, elinewidth=.8, label=lb)
    a.set_ylabel(yl); a.axhline(RES["K_normal"] if k else 0, color="#bbb", lw=.8, ls=":")
ax[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncols=2); ax[1].set_xticks(range(1999, 2027, 3)); ax[1].set_xlim(1998.3, 2026.7); letter(ax[0], "a", -.1); letter(ax[1], "b", -.1); save(fig, "fig_day_night.png")

fig, a = plt.subplots(figsize=(7, 2.7)); k0, k1 = VOL["raw"]["m"][:, 1], VOL["ew94"]["m"][:, 1]; a.vlines(YRS, k1, k0, color="#cccccc", lw=2, zorder=1)
a.plot(YRS, k0, "o", color="black", ms=5, label="Actual returns"); a.plot(YRS, k1, "o", mfc="white", mec="black", ms=5, label="Volatility-adjusted returns"); a.axhline(RES["K_normal"], color="#999", lw=.8, ls=":", label="Normal distribution")
a.set_ylabel("MAD kurtosis, K\n(mean of nine sectors)"); a.set_xticks(range(1999, 2027, 3)); a.set_xlim(1998.3, 2026.7); a.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncols=3); save(fig, "fig_volatility.png")
# two small trees used as a running example
def toy(a, heights, order, title, new=None):
    n = 4; (x1, x2) = (order[0], order[1]); xs = {k: i for i, k in enumerate(order)}; a.set_xlim(-.6, 3.6); a.set_ylim(0, 4.7); lw = 1.8
    def join(p, q, h, hp, hq): a.plot([p, p, q, q], [hp, h, h, hq], color="#555555", lw=lw, solid_joinstyle="miter", solid_capstyle="butt"); a.text((p + q) / 2 + (0 if h == 4 else .1), h + .08, f"{h:g}", ha="center" if h == 4 else "left", va="bottom", fontsize=8); return (p + q) / 2
    if heights == (4, 2, 1): l = join(0, 1, 1, 0, 0); r_ = join(2, 3, 2, 0, 0); join(l, r_, 4, 1, 2)
    else: r_ = join(2, 3, 1, 0, 0); m = join(1, r_, 3, 0, 1); join(0, m, 4, 0, 3)
    a.scatter(range(4), [0] * 4, s=150, c="white", edgecolors="black", linewidths=1.1, zorder=5, clip_on=False)
    for i, k in enumerate(new or order): a.text(i, 0, k, ha="center", va="center", fontsize=8, zorder=6)
    a.set_xticks([]); a.set_yticks(range(5)); a.spines["bottom"].set_visible(False); a.set_title(title, pad=6)
fig, ax = plt.subplots(1, 3, figsize=(7, 2.3)); fig.subplots_adjust(left=.07, right=.99, top=.86, bottom=.07, wspace=.2)
toy(ax[0], (4, 2, 1), "ABCD", "Tree $T$ (balanced)"); toy(ax[1], (4, 3, 1), "ABCD", "Tree $T'$ (caterpillar)"); toy(ax[2], (4, 3, 1), "ABCD", "$T'$ after the best renaming", "CDAB"); ax[0].set_ylabel("Merge height")
for a, l in zip(ax, "abc"): letter(a, l, -.14, 1.06)
save(fig, "fig_toy_trees.png")
UT = np.array([[0, 1, 4, 4], [1, 0, 4, 4], [4, 4, 0, 2], [4, 4, 2, 0]], float); UV = np.array([[0, 4, 4, 4], [4, 0, 3, 3], [4, 3, 0, 1], [4, 3, 1, 0]], float)
RES["toy"] = dict(dH=float(np.abs(np.array([4, 2, 1]) - [4, 3, 1]).mean()), dC=float(.5 * np.sqrt(((UT - UV) ** 2).mean())), dGW=float(gw(UT, UV)), renaming=gw(UT, UV, True)[1].tolist())
RES["draw_shift"] = SHIFT
json.dump(RES, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
print("finished")
