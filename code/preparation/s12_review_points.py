"""Peak-ZT points from the Table 1 of Wang et al., Adv. Mater. 2025 (2020-2024 SnTe papers) for papers absent from our data."""
import re, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
V = pd.read_csv("external_dbs/review_table/wang_table_values.csv")            # material, ZT, T, sig, S, PF, k, ref
ST = pd.read_csv("external_dbs/review_table/wang_table1_status.csv")[["ref", "doi", "status", "kind", "material"]].drop_duplicates(["ref", "material"])
V = V.merge(ST, on=["ref", "material"], how="left")
V = V[(V.status == "MISSING") & V.kind.isin(["doped bulk", "composite/alloy"])]
def comp_of(s):
    s = s.replace("𝛽-", "").replace("β-", "").replace("–", "-").replace(" ", "")
    second = []; wt = "wt" in s
    s = re.sub(r"wt\.?", "", s)
    def C(x): return Composition(x)
    m = re.match(r"^([\d.]+)%([A-Za-z0-9.()]+)[+/](.+)$", s)            # 3%Na+Sn1.03Te, 0.35%Cu/Sn0.94Mn0.09Te
    if m:
        base = C(m.group(3)); add = C(m.group(2)); f = float(m.group(1)) / 100
        return (base.fractional_composition * (1 - f) + add.fractional_composition * f), [m.group(2)], wt
    parts = re.split(r"(?<=[A-Za-z0-9)])[-+](?=[\d.]*%|[A-Z][a-z]?[\d.]+$)", s)
    base = parts[0]; comp = None
    for p in parts[1:]:
        mm = re.match(r"^([\d.]+)%(.+)$", p)
        if mm: second.append((mm.group(2), float(mm.group(1)) / 100))
        else: second.append((p, None))
    b = C(base)
    comp = b.fractional_composition
    for name, f in second:
        a = C(name).fractional_composition if f is not None else C(name)
        if f is None: comp = (b + C(name)).fractional_composition
        else: comp = comp * (1 - f) + a * f
    names = [n for n, _ in second]
    if re.search(r"\)\s*[\d.]+\s*\(", base) or re.search(r"\([A-Z][^)]*\)[\d.]+$", base): names.append("bracketed second component")
    return comp, names, wt
out, fail = [], []
for r in V.itertuples():
    try:
        c, names, wt = comp_of(r.material); d = {str(k): v for k, v in c.fractional_composition.items()}
    except Exception as e:
        fail.append(r.material); continue
    ok = "Te" in d and d.get("Sn", 0) + d.get("Te", 0) >= 0.85 and 0.6 <= d.get("Sn", 0) / d["Te"] <= 1.6
    out.append(dict(doi=r.doi, material=r.material, formula=Composition(d).formula, T=int(r.T), S=r.S, sigma=r.sig, kappa=r.k, ZT_rep=r.ZT,
                    ZT=(r.S * 1e-6) ** 2 * r.sig * 100 * r.T / r.k, second_phase=";".join(map(str, names)), wt_percent=wt, in_family=ok))
O = pd.DataFrame(out); O["consistent"] = (O.ZT / O.ZT_rep - 1).abs() <= 0.25
print("rows", len(V), "parsed", len(O), "failed", len(fail), fail)
print("in family", O.in_family.sum(), "consistent", (O.in_family & O.consistent).sum(), "| T range", O["T"].min(), O["T"].max())
O.to_csv("paper/results/v9/review_points.csv", index=False)
print(O[O.in_family & O.consistent][["material", "formula", "T", "ZT", "second_phase"]].head(12).to_string())
print("excluded (family):", O[~O.in_family].material.tolist())
