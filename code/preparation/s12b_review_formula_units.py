"""Release 1.1.0: review-table compositions converted with the formula-unit convention used for all other records and for the
candidate recipes. A percentage x of an added phase P in host H is read as x mol% of formula units, (H)1-x(P)x, and converted to
atomic fractions only after mixing; a weight percentage is first converted with the molar masses; carbon nanotubes and graphene
are carbon. Updates paper/results/v9/review_points.csv and the review rows of paper/results/v9/snte_300_900_phases.pkl, and relabels the
second phases of all records with the rules of composite_rules.py (carbon additives and Te-rich constituents without Sn)."""
import re, sys, numpy as np, pandas as pd
from pymatgen.core import Composition
sys.path.insert(0, "paper/code")
from review_comp import comp_of, mixfrac, C
from composite_rules import phase, pclass, CARBON
V = "paper/results/v9/"
R = pd.read_csv(V + "review_points.csv")
new, fam = [], []
for r in R.itertuples():
    c, names, wt = comp_of(r.material); d = {str(k): v for k, v in c.fractional_composition.items()}
    new.append(Composition(d).formula)
    fam.append(bool("Te" in d and d.get("Sn", 0) + d.get("Te", 0) >= 0.85 and 0.6 <= d.get("Sn", 0) / d["Te"] <= 1.6))
R["formula_previous"] = R.formula; R["formula"] = new; R["in_family_previous"] = R.in_family; R["in_family"] = fam
R.to_csv(V + "review_points.csv", index=False)
chg = R[(R.formula != R.formula_previous) & R.in_family_previous & R.consistent]
print("review rows with a changed composition:", len(chg)); print("left the family:", R[R.in_family_previous & ~R.in_family].material.tolist())
A = pd.read_pickle(V + "snte_300_900_phases.pkl")
isr = A.src == "review"; key = A.sample_id
RR = R[R.consistent].copy(); RR["sample_id"] = "R:" + RR.doi + "|" + RR.material
mp = dict(zip(RR.sample_id, RR.formula)); fm = dict(zip(RR.sample_id, RR.in_family))
miss = set(key[isr]) - set(mp); assert not miss, miss
drop = isr & ~key.map(fm).fillna(True).astype(bool)
print("review records removed by the composition rule:", A.loc[drop, "raw"].tolist())
A.loc[isr, "comp"] = key[isr].map(mp)
A = A[~drop].reset_index(drop=True)
# second phases of all records with the shared rules (composite_rules.py); changes against the stored labels are printed
old = A[["ph", "ph_frac", "ph_class"]].copy()
P = A.raw.map(phase); A["ph_frac"] = [p[0] for p in P]; A["ph"] = [p[1] for p in P]; A["ph_class"] = A.ph.map(pclass)
# weight-percent composites: second-phase fraction in formula units (compounds and carbon additives)
for i in A.index[(A.src == "review") & A.raw.str.contains("wt")]:
    m = re.search(r"\+([\d.]+)\s*wt\.?%\s*([A-Za-z0-9]+)", A.at[i, "raw"].replace(" ", ""))
    if not m: continue
    add = C(m.group(2)); carbon = bool(CARBON.match(m.group(2)))
    if len(add.elements) > 1 or carbon:
        host = Composition(A.at[i, "raw"].split("+")[0].replace(" ", ""))
        A.at[i, "ph_frac"] = mixfrac(float(m.group(1)), add, host, True); A.at[i, "ph"] = "C" if carbon else m.group(2); A.at[i, "ph_class"] = "other"
        print("weight-percent phase:", A.at[i, "raw"], A.at[i, "ph"], round(A.at[i, "ph_frac"], 4))
chg = (old.ph.fillna("") != A.ph.fillna("")) | ~np.isclose(old.ph_frac.astype(float), A.ph_frac.astype(float)) | (old.ph_class != A.ph_class)
print("records with changed second-phase labels:", int(chg.sum()))
print(pd.concat([A.loc[chg, ["SID", "raw"]], old[chg].add_suffix("_old"), A.loc[chg, ["ph", "ph_frac", "ph_class"]]], axis=1).drop_duplicates("raw").to_string())
A.to_pickle(V + "snte_300_900_phases.pkl")
print("records", len(A), "papers", A.SID.nunique(), "review", int((A.src == "review").sum()))
