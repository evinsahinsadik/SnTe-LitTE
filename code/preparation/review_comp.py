"""Formula-unit conversion of review-table compositions (release 1.1.0)."""
import re
from pymatgen.core import Composition
CARBON = re.compile(r"(SWCNTs?|MWCNTs?|CNTs?|[Gg]raphene|rGO|GO)$")
def C(x):
    x = x.strip()
    if CARBON.match(x): return Composition("C")
    return Composition(x)
def mixfrac(pct, add, host, wt):
    """mole fraction of additive formula units for pct (mol% of formula units, or wt% if wt)"""
    f = pct / 100
    if not wt: return f
    na = f / add.weight; nh = (1 - f) / host.weight
    return float(na / (na + nh))
def comp_of(s):
    s = s.replace("𝛽-", "").replace("β-", "").replace("–", "-").replace(" ", "")
    wt = "wt" in s
    s = re.sub(r"wt\.?", "", s)
    m = re.match(r"^([\d.]+)%([A-Za-z0-9.()]+)[+/](.+)$", s)            # 3%Na+Sn1.03Te, 0.35%Cu/Sn0.94Mn0.09Te
    if m:
        host = C(m.group(3)); add = C(m.group(2)); f = mixfrac(float(m.group(1)), add, host, wt)
        return host * (1 - f) + add * f, [m.group(2)], wt
    parts = re.split(r"(?<=[A-Za-z0-9)])[-+](?=[\d.]*%|[A-Z][a-z]?[\d.]+$|[A-Z]{2,}|[Gg]raphene)", s)
    comp = C(parts[0]); names = []
    for p in parts[1:]:
        mm = re.match(r"^([\d.]+)%(.+)$", p)
        if mm:
            add = C(mm.group(2)); f = mixfrac(float(mm.group(1)), add, comp, wt)
            comp = comp * (1 - f) + add * f; names.append(mm.group(2))
        else:
            comp = comp + C(p); names.append(p)
    if re.search(r"\)\s*[\d.]+\s*\(", parts[0]) or re.search(r"\([A-Z][^)]*\)[\d.]+$", parts[0]): names.append("bracketed second component")
    return comp, names, wt
