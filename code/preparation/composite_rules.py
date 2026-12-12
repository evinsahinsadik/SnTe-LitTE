"""Second-phase rules shared by s14_phases.py and s12b_review_formula_units.py (release 1.1.0).

A composition string is split into constituents. Constituents with Sn + Te >= 60 at.% form the host, except Te-rich compounds without Sn (cation fraction >= 0.3).
Constituents that form solid solutions with SnTe are treated as alloying, not as second phases: PbTe and GeTe, and the
sesquitellurides In2Te3, Sb2Te3 and Bi2Te3 (cations In, Sb or Bi only; anions Te, optionally with I). All other added compounds,
and carbon additives (graphene, nanotubes), are second phases. The phase fraction is given in formula units relative to
SnTe-type host units; a host written as a multiple formula unit (e.g. Sn12Sb2Te15) counts as as many host units as it has cations.
Release 1.0.0 identified the host by Sn + Te >= 60 at.% alone, so Te-rich constituents without Sn (In2Te3, Sb2Te3, BiTe1.5, NiTe2)
were classed as host; the rule above keeps In2Te3, Sb2Te3 and Bi2Te3 as alloying, now also with iodine, and makes NiTe2 a phase."""
import re
from pymatgen.core import Composition

CARBON = re.compile(r"(SWCNTs?|MWCNTs?|CNTs?|[Gg]raphene|rGO|GO|C)$")
ANIONS = {"Te", "Se", "S", "O", "Cl", "Br", "I", "C", "N", "Sb", "Bi"}


def _els(f): return {str(e) for e in Composition(f).elements}


def host_like(f):
    """Sn + Te >= 60 at.%, except Te-rich compounds without Sn (cation fraction >= 0.3, e.g. In2Te3, Sb2Te3, BiTe1.5, NiTe2);
    sublattice groups such as (Sn0.8Pb0.2), Mn0.03Te or (Te0.989Se0.011) stay part of the host"""
    try: d = Composition(f).fractional_composition.as_dict()
    except Exception: return False
    cat = sum(v for k, v in d.items() if k not in ("Te", "Se", "S", "I", "Cl", "Br", "O"))
    if d.get("Sn", 0) == 0 and cat >= 0.3: return False
    return d.get("Sn", 0) + d.get("Te", 0) >= 0.6


def alloying(f):
    el = _els(f)
    if el in ({"Pb", "Te"}, {"Ge", "Te"}): return True                         # complete solid solutions with SnTe
    cat = el - {"Te", "I"}
    return "Te" in el and bool(cat) and cat <= {"In", "Sb", "Bi"}                # sesquitellurides In2Te3, Sb2Te3, Bi2Te3


def host_units(f, n):
    """number of SnTe-type host units in n formula units of the host constituent f"""
    d = Composition(f).as_dict(); cat = sum(v for k, v in d.items() if k not in ("Te", "Se", "S", "I", "Cl", "Br", "O"))
    return n * (round(cat) if cat >= 1.5 else 1)


def phase(s):
    """(fraction of second-phase formula units, phase formula) or (0, None)"""
    s0 = str(s).replace(" ", "").replace("𝛽-", "").replace("β-", "").replace("–", "-")
    m = re.search(r"[-+]([\d.]+)%([A-Z][A-Za-z0-9.]*)", s0)                     # A-5%Cu2Te, SnTe+5%AgBiSe2
    if m:
        if CARBON.match(m.group(2)): return float(m.group(1)) / 100, "C"
        if len(Composition(m.group(2)).elements) > 1: return float(m.group(1)) / 100, m.group(2)
    groups = re.findall(r"\(([^()]+)\)([\d.]*)", s0)
    if groups:
        outside = re.sub(r"\(([^()]+)\)([\d.]*)", "", s0)
        units = []
        if outside and re.search(r"[A-Z]", outside): units.append((outside, 1.0))
        for g, n in groups: units.append((g, float(n) if n else 1.0))
        hosts = [u for u in units if host_like(u[0])]
        others = [u for u in units if not host_like(u[0]) and len(_els(u[0])) > 1 and (_els(u[0]) & ANIONS) and not alloying(u[0])]
        if hosts and others:
            ph = max(others, key=lambda u: u[1])
            return ph[1] / (sum(host_units(*u) for u in hosts) + sum(u[1] for u in others)), ph[0]
    return 0.0, None


def pclass(ph):
    if ph is None: return "none"
    el = _els(ph)
    if "Cu" in el: return "Cu"
    if "Ag" in el: return "Ag"
    if el & {"Mn", "Cd", "Zn", "Pb", "Ge", "Mg", "Ca", "Sr", "Pr"}: return "M2+"
    if el & {"Bi", "Sb", "In"}: return "M3+"
    return "other"
