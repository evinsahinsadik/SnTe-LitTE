"""Second-phase descriptors (type and fraction) and the search for the highest ZT with composite scenarios."""
import re, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.stats import spearmanr
from itertools import combinations
D = pd.read_pickle("paper/results/v9/snte_300_900.pkl"); D["raw"] = D.comp
RV = pd.read_csv("paper/results/v9/review_points.csv"); RV = RV[RV.in_family & RV.consistent]
rv = pd.DataFrame(dict(SID="R:" + RV.doi, sample_id="R:" + RV.doi + "|" + RV.material, comp=RV.formula, raw=RV.material, T=RV["T"], S=RV.S, sigma=RV.sigma, kappa=RV.kappa, ZT=RV.ZT, src="review"))
A = pd.concat([D, rv], ignore_index=True)
def snte_like(f):
    try: d = Composition(f).fractional_composition.as_dict()
    except Exception: return False
    return d.get("Sn", 0) + d.get("Te", 0) >= 0.6
def phase(s):
    """returns (fraction of second-phase formula units, phase formula) or (0, None)"""
    s0 = str(s).replace(" ", "").replace("𝛽-", "").replace("β-", "").replace("–", "-")
    m = re.search(r"[-+]([\d.]+)%([A-Z][A-Za-z0-9.]*)", s0)                     # A-5%Cu2Te, SnTe+5%AgBiSe2
    if m and len(Composition(m.group(2)).elements) > 1: return float(m.group(1)) / 100, m.group(2)
    groups = re.findall(r"\(([^()]+)\)([\d.]*)", s0)
    if groups:
        outside = re.sub(r"\(([^()]+)\)([\d.]*)", "", s0)
        units = []
        if outside and re.search(r"[A-Z]", outside): units.append((outside, 1.0))
        for g, n in groups: units.append((g, float(n) if n else 1.0))
        hosts = [u for u in units if snte_like(u[0])]; others = [u for u in units if not snte_like(u[0]) and len(Composition(u[0]).elements) > 1 and ({str(e) for e in Composition(u[0]).elements} & {'Te','Se','S','O','Cl','Br','I','C','N','Sb','Bi'})]
        others = [u for u in others if {str(e) for e in Composition(u[0]).elements} not in ({'Pb', 'Te'}, {'Ge', 'Te'})]   # complete solid solutions with SnTe: alloying, not a second phase
        if hosts and others:
            ph = max(others, key=lambda u: u[1]); return ph[1] / (sum(u[1] for u in hosts) + sum(u[1] for u in others)), ph[0]
    return 0.0, None
def pclass(ph):
    if ph is None: return "none"
    el = {str(e) for e in Composition(ph).elements}
    if "Cu" in el: return "Cu"
    if "Ag" in el: return "Ag"
    if el & {"Mn", "Cd", "Zn", "Pb", "Ge", "Mg", "Ca", "Sr", "Pr"}: return "M2+"
    if el & {"Bi", "Sb", "In"}: return "M3+"
    return "other"
P = A.raw.map(phase); A["ph_frac"] = [p[0] for p in P]; A["ph"] = [p[1] for p in P]; A["ph_class"] = A.ph.map(pclass)
print(A.drop_duplicates("sample_id").groupby("ph_class").agg(samples=("sample_id", "size"), papers=("SID", "nunique"), median_frac=("ph_frac", "median")))
print(A[A.ph_class != "none"].drop_duplicates("ph").groupby("ph_class").ph.apply(lambda x: ", ".join(sorted(set(x))[:12])).to_string())
A.to_pickle("paper/results/v9/snte_300_900_phases.pkl")
