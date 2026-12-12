"""Same-paper comparisons of identical compositions prepared by different routes (Table S9, lower part; main text: factors of
0.5-2.4). Uses the Starrydata2 sample names, which state the route of each sample, and the interpolated ZT of the extended set.
Writes paper/results/v18/route_samepaper.csv (columns: paper, T, comp, n, ratio_median, min, max)."""
import re, numpy as np, pandas as pd
D = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl"); D = D[D.src == "Starrydata2"].copy()
S = pd.read_csv("data/sd/ThermoelectricMaterials_samples.csv.gz", usecols=["sample_name", "sample_id", "SID"], low_memory=False)
name = dict(zip(S.SID.astype(str) + "|" + S.sample_id.astype(str), S.sample_name.astype(str)))
D["name"] = D.sample_id.astype(str).map(name)
def tag(paper, n):
    if paper == "642": return n.split(",")[-1].strip()                          # BTST-m, HP / CPA / STS
    if paper == "2833": return "annealed" if re.match(r"an+ealed", n) else "as-sintered"   # "un" = as sintered
    if paper == "18607": return "ingot" if n == "Ingot" else "ingot+milling"
def key(paper, n, comp):
    if paper == "642": return n.split(",")[0].strip()                           # BTST-m
    if paper == "2833": return comp
    if paper == "18607": return n                                               # milling time
rows = []
for paper, T, pairs in [("642", 600, [("HP", "CPA"), ("STS", "CPA")]), ("642", 700, [("HP", "CPA"), ("STS", "CPA")]),
                        ("2833", 600, [("annealed", "as-sintered")]), ("2833", 800, [("annealed", "as-sintered")]),
                        ("18607", 600, [("ingot+milling", "ingot")]), ("18607", 800, [("ingot+milling", "ingot")])]:
    d = D[(D.SID.astype(str) == paper) & (D["T"] == T)].copy()
    d["route"] = [tag(paper, n) for n in d.name]; d["k"] = [key(paper, n, c) for n, c in zip(d.name, d.comp)]
    for a, b in pairs:
        A = d[d.route == a]; B = d[d.route == b]
        if paper == "18607": r = A.ZT.values / B.ZT.values[0]                    # every milled sample against the ingot
        else:
            m = A.merge(B, on="k", suffixes=("_a", "_b")); r = (m.ZT_a / m.ZT_b).values
        rows.append(dict(paper=int(paper), T=T, comp=f"{a}/{b}", n=len(r), ratio_median=float(np.median(r)), min=float(r.min()), max=float(r.max())))
out = pd.DataFrame(rows); out.to_csv("paper/results/v18/route_samepaper.csv", index=False); print(out.round(3).to_string(index=False))
