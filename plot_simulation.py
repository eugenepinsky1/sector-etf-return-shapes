"""Figure of the simulation study. Usage: python plot_simulation.py OUT_DIR"""
import os, sys
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = globals().get("SIM_OUT") or sys.argv[1]
d = pd.read_csv(os.path.join(OUT, "simulation.csv"))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "axes.linewidth": .8, "font.family": "DejaVu Sans"})
ST = {"points": ("black", "o", "-", "Points, $D$"), "label": ("#444444", "s", "--", "Label-matched, $d_C$"), "gw": ("#777777", "^", "-.", "Gromov–Wasserstein, $d_{GW}$"), "height": ("#a0a0a0", "D", ":", "Height profile, $d_H$")}
def curve(a, sc, k, null, xs=None):
    for st, (c, m, ls, lb) in ST.items():
        q = d[(d.scenario == sc) & (d.measure == k) & (d.statistic == st)]
        if q.empty: continue
        if null: q = pd.concat([d[(d.scenario == null) & (d.strength == 0) & (d.n == 252) & (d.measure == k) & (d.statistic == st)], q]) if not (q.strength == 0).any() else q
        q = q.sort_values("n" if xs else "strength"); a.plot(q.n if xs else q.strength, q.rate, color=c, marker=m, ls=ls, ms=4.5, lw=1.4, label=lb, mfc="white" if st in ("gw", "height") else c)
    a.axhline(.05, color="#bbbbbb", lw=.7, zorder=0); a.set_ylim(-.03, 1.05); a.set_yticks([0, .25, .5, .75, 1])
fig, ax = plt.subplots(3, 3, figsize=(7, 6.6)); fig.subplots_adjust(left=.085, right=.99, top=.955, bottom=.13, hspace=.55, wspace=.22)
for r, (k, nm) in enumerate((("mad", "MAD"), ("lmom", "L-moments"))):
    for c, (sc, t) in enumerate((("common", "common change"), ("groups", "three sectors"), ("exchange", "roles exchanged"))):
        curve(ax[r, c], sc, k, "common"); ax[r, c].set_title(f"{nm}: {t}"); ax[r, c].set_xlabel("Increase in $K$"); ax[r, c].set_xticks([0, .03, .06, .09, .12])
curve(ax[2, 0], "level", "comove", "level"); ax[2, 0].set_title("Co-movement: level"); ax[2, 0].set_xlabel("Shift of correlations toward 1")
curve(ax[2, 1], "rearranged", "comove", "level"); ax[2, 1].set_title("Co-movement: exchange"); ax[2, 1].set_xlabel("Degree of exchange")
a = ax[2, 2]; g = pd.concat([d[(d.scenario == "groups") & (d.strength == .06)].assign(scenario="groups_n"), d[d.scenario == "groups_n"]]); full = d; d = pd.concat([d[d.scenario != "groups_n"], g]); curve(a, "groups_n", "mad", None, True)
a.set_xscale("log"); a.set_xticks([252, 504, 1260, 2520], ["1", "2", "5", "10"]); a.minorticks_off(); a.set_title("MAD: longer samples"); a.set_xlabel("Years of data in each period")
for i, x in enumerate(ax.flat): x.text(-.2, 1.06, "abcdefghi"[i], transform=x.transAxes, fontweight="bold", fontsize=10, va="bottom")
for x in ax[:, 0]: x.set_ylabel("Detection rate")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncols=4, bbox_to_anchor=(.53, 0), handlelength=2.6, columnspacing=1.4)
p = os.path.join(OUT, "fig_simulation.png"); fig.savefig(p)
if globals().get("CHECK"): CHECK(fig, p, 7.2, 6.5)
plt.close(fig)
