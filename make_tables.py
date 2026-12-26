"""LaTeX tables from results.json and shape_measures.csv. Usage: python make_tables.py OUT_DIR TABLE_DIR"""
import json, sys, numpy as np, pandas as pd
R = json.load(open(sys.argv[1] + "/results.json")); d = pd.read_csv(sys.argv[1] + "/shape_measures.csv"); T = sys.argv[2]
w = lambda n, s: open(f"{T}/{n}.tex", "w").write(s)
row = lambda *c: " & ".join(map(str, c)) + r"\\" + "\n"
m = lambda x, k=3: f"{x:.{k}f}".replace("-", "$-$")
head = lambda spec, h: f"\\begin{{tabularx}}{{\\textwidth}}{{{spec}}}\n\\toprule\n" + row(*[f"\\textbf{{{x}}}" for x in h]) + "\\midrule\n"
end = "\\bottomrule\n\\end{tabularx}\n"
A, L, C = R["mad"], R["lmom"], R["classical"]; tri = (A, L, C)
s = head("p{6.6cm}CCC", ["", "MAD ($G$, $K$)", "L-moments ($\\tau_3$, $\\tau_4$)", "Classical"])
s += row("Standard error of skewness, one ETF and year", *[m(x["se"][0]) for x in tri]) + row("Standard error of kurtosis, one ETF and year", *[m(x["se"][1]) for x in tri])
s += row("Range of skewness, all ETF-years", *[f"{m(x['skew'][0], 2)} to {m(x['skew'][1], 2)}" for x in tri]) + row("Range of kurtosis, all ETF-years", *[f"{m(x['kurt'][0], 2)} to {m(x['kurt'][1], 2)}" for x in tri])
s += row("$I^2$ across years, mean skewness", *[f"{100*x['I2'][0][1]:.0f}\\%" for x in tri]) + row("$I^2$ across years, mean kurtosis", *[f"{100*x['I2'][1][1]:.0f}\\%" for x in tri])
s += row("Years with sector spread beyond noise ($p<0.05$)", *[f"{len(x['within'])} of 28" for x in tri]) + row("\\quad after false discovery rate control", *[x["within_bh"] for x in tri])
s += row("Year pairs that differ, false discovery rate 5\\%", *[f"{x['pairs_bh']} of 378" for x in tri]) + row("\\quad without dividing by standard errors", *[f"{x['unscaled']['pairs_bh']} of 378" for x in tri])
s += row("Largest change in kurtosis from omitting one day (sd)", *[m(x["drop_max"][1], 2) for x in tri]) + row("Largest change in skewness from omitting one day (sd)", *[m(x["drop_max"][0], 2) for x in tri]) + row("Years with SPY kurtosis above sector mean", *[f"{x['spy_above']} of 28" for x in tri]) + end
w("measures", s)
nm = dict(mad="Shape, ($G$, $K$)", lmom="Shape, ($\\tau_3$, $\\tau_4$)", comove="Co-movement"); s = head("p{2.9cm}p{1.4cm}CCCCCC", ["Tree", "Linkage", "$d_H$ ratio", "$d_{GW}$ ratio", "$d_C$ ratio", "$d_H$ \\%", "$d_{GW}$ \\%", "$d_C$ \\%"])
for i, t in enumerate(R["trees"]):
    r = t["raw"]; s += row(nm[t["kind"]] if i % 3 == 0 else "", t["linkage"].capitalize(), *[m(a / b, 2) for a, b in zip(r["between"], r["noise"])], *[f"{100*x:.0f}" for x in r["above"]]) + ("\\midrule\n" if i in (2, 5) else "")
w("trees", s + end)
s = head("p{2.9cm}p{1.4cm}CCCCC", ["Tree", "Linkage", "Colless range", "Colless sd, years", "Colless sd, noise", "Sackin sd, years", "Sackin sd, noise"])
for i, t in enumerate(R["trees"]): s += row(nm[t["kind"]] if i % 3 == 0 else "", t["linkage"].capitalize(), f"{t['colless'][0]:.2f}--{t['colless'][1]:.2f}", m(t["colless_sd"]), m(t["colless_noise"]), m(t["sackin_sd"]), m(t["sackin_noise"])) + ("\\midrule\n" if i in (2, 5) else "")
w("balance", s + end)
s = head("p{2.9cm}p{1.4cm}CCCCCC", ["Tree", "Linkage", "$d_H$ ratio", "$d_{GW}$ ratio", "$d_C$ ratio", "$d_H$ \\%", "$d_{GW}$ \\%", "$d_C$ \\%"])
for i, t in enumerate(R["trees"]):
    r = t["scaled"]; s += row(nm[t["kind"]] if i % 3 == 0 else "", t["linkage"].capitalize(), *[m(a / b, 2) for a, b in zip(r["between"], r["noise"])], *[f"{100*x:.0f}" for x in r["above"]]) + ("\\midrule\n" if i in (2, 5) else "")
w("trees_scaled", s + end)
D, N = R["day"], R["night"]; s = head("p{6.0cm}CCC", ["", "Full day", "Daytime", "Overnight"])
s += row("Mean absolute deviation, average (\\%)", *[m(100 * x, 2) for x in (R["full_size"], D["size"], N["size"])]) + row("Mean of $K$, all years", m(R["full_k"]), m(D["kbar"]), m(N["kbar"]))
s += row("Lowest and highest yearly mean of $K$", *[f"{m(x[0])} ({y[0]}), {m(x[1])} ({y[1]})" for x, y in ((A["kbar"], A["kbar_years"]), (D["krange"], D["kyears"]), (N["krange"], N["kyears"]))])
s += row("$I^2$ across years, mean $K$", *[f"{100*x:.0f}\\%" for x in (A["I2"][1][1], D["I2"][1], N["I2"][1])]) + row("$I^2$ across years, mean $G$", *[f"{100*x:.0f}\\%" for x in (A["I2"][0][1], D["I2"][0], N["I2"][0])])
s += row("Years with sector spread beyond noise ($p<0.05$)", len(A["within"]), len(D["within"]), len(N["within"])) + row("\\quad after false discovery rate control", A["within_bh"], D["within_bh"], N["within_bh"]) + row("Year pairs that differ, false discovery rate 5\\%", A["pairs_bh"], D["pairs_bh"], N["pairs_bh"]) + end
w("sessions", s)
V = R["vol"]; ln = [("raw", "None (actual returns)"), ("ew94", "Past only, $\\lambda=0.94$"), ("ew90", "Past only, $\\lambda=0.90$"), ("c21", "Centered, 21 days"), ("c63", "Centered, 63 days")]
s = head("p{3.0cm}p{2.0cm}CCCCC", ["Volatility estimate", "Range of mean $K$", "Heavier-tailed years", "Other years", "Gap", "$Q$", "$K$, i.i.d. normal"])
for k, l in ln: v = V[k]; s += row(l, f"{v['range'][0]:.3f}--{v['range'][1]:.3f}", m(v["heavy"]), m(v["other"]), m(v["heavy"] - v["other"]), m(v["Q"], 1), m(v["ref"]))
w("volatility", s + end)
s = head("CCCCCCCCC", ["Year", "Days", "$\\bar G$", "$\\bar K$", "$K$, SPY", "$\\bar\\tau_3$", "$\\bar\\tau_4$", "$\\tau_4$, SPY", "Support"])
for y, g in d.groupby("year"):
    q = g[g.ticker != "SPY"]; p = g[g.ticker == "SPY"].iloc[0]; star = "*" if y in A["heavy"] else ""
    s += row(f"{y}{star}", int(p.n_days), m(q.G.mean()), m(q.K.mean()), m(p.K), m(q.tau3.mean()), m(q.tau4.mean()), m(p.tau4), m(A["stability"][str(y)], 2))
w("years", s + end)
print("tables written")
