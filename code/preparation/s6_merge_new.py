"""Turn digitized papers into rows with the same columns as all_hosts.pkl (host SnTe)."""
import json, numpy as np, pandas as pd
from pymatgen.core import Composition
D = json.load(open("work/extend/digitized/new_papers.json"))
rows = []
for doi, v in D.items():
    base = doi.split("#")[0]
    for name, s in v["samples"].items():
        for i, T in enumerate(v["T"]):
            S_, sg = s["S"][i], s["sig"][i]
            k = s["k"][i] if s.get("k") else None
            if S_ is None or sg is None: continue
            zt = s["ZT"][i] if s.get("ZT") else None
            if zt is None and k: zt = (S_ * 1e-6) ** 2 * sg * 100 * T / k
            rows.append(dict(host="SnTe", SID="N:" + base, sample_id=f"{base}|{name}", T=T, formula=s["f"], S=S_, sigma=sg,
                             kappa=k, ZT=zt, kind="orig" if k else "S_sigma", anomalous="ANOMALOUS" in v.get("note", "")))
b = pd.read_csv("work/extend/digitized/batch0.csv")
for _, r in b.iterrows():
    rows.append(dict(host="SnTe", SID="N:" + r.DOI, sample_id=f"{r.DOI}|{r['sample']}", T=r["T"], formula=r.composition, S=r.S_uVK,
                     sigma=r.sigma_Scm, kappa=r.kappa, ZT=r.ZT, kind="orig", anomalous=False))
N = pd.DataFrame(rows)
N = N[N["T"].isin([300, 400, 500, 600, 700, 800])]
N["logsig"] = np.log10(N.sigma)
# family filter as in build.py
def member(f):
    d = {str(k): v for k, v in Composition(f).fractional_composition.items()}
    return d.get("Sn", 0) + d.get("Te", 0) >= 0.85 and 0.6 <= d.get("Sn", 0) / d["Te"] <= 1.6
N = N[N.formula.map(member)]
t = pd.read_pickle("work/starry_tab.pkl")
dois = set(t.DOI.dropna().str.lower())
N["in_starry"] = N.SID.str[2:].str.lower().isin(dois)
print(N.groupby("SID").agg(samples=("sample_id", "nunique"), rows=("T", "size"), kind=("kind", "first"), starry=("in_starry", "first"), anom=("anomalous", "first")))
print("total rows", len(N), "papers", N.SID.nunique(), "full rows", (N.kind == "orig").sum())
N.to_pickle("work/extend/new_rows.pkl")
