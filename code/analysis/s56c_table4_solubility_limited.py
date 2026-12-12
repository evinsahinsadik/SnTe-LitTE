"""Sensitivity check of Table 4 (SI Section S12): the candidate search of s56_table4_873.py (sections 1 and 2, same rules, models and seeds)
restricted to the reported solubility limits, Mn <= 0.15 (MnTe) and Zn <= 0.01 (ZnTe). Writes paper/results/v40/solubility_limited_*.
The s24c setup is executed with its output folder redirected; Table 4 and the frozen predictions are not touched."""
import json, re, hashlib, numpy as np, pandas as pd
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers
from itertools import combinations
src = open("paper/code/s24c_extended.py").read().split("# ------------------------------------------------------------------ 2. candidate search")[0]
src = src.replace('O = "paper/results/v16/"', 'O = "paper/results/v40/tmp_"')
ns = {}; exec(compile(src, "s24c_setup", "exec"), ns)
A, feat, boot, X3, Y, mk, ELS = ns["A"], ns["feat"], ns["boot"], ns["X3"], ns["Y"], ns["mk"], ns["ELS"]
O = "paper/results/v40/solubility_limited_"; TD = 873
# ---------------- 1. candidate grid (identical rules to s24c section 2)
TOX = ("Pb", "Cd", "Hg", "Tl")                                  # toxic elements excluded from the design search (lead-free goal; Pb already excluded in s24c)
hasph = (A.ph_class != "none").values; dop = A.nd.values > 0; EL = [e for e in ELS if e not in ("Sn", "Te") + TOX]; xs = {}
for e in EL:
    v = np.array([2 * d[e] for d in A[dop & ~hasph].ex if e in d]); np_ = A[A.ex.map(lambda d: e in d).values].SID.nunique()
    if np_ >= 3 and len(v) >= 5: xs[e] = np.unique(np.round(np.quantile(v, [0.25, 0.5, 0.75, 0.95]), 3))
tot_max = np.quantile([2 * sum(d.values()) for d in A[dop & ~hasph].ex], 0.95)
seen = {}
for sid, d in zip(A.SID[~hasph], A.ex[~hasph]):
    if 1 <= len(d) <= 3: seen.setdefault(tuple(sorted(d)), set()).add(sid)
cands = [{e: a} for e in xs for a in xs[e] if len(seen.get((e,), ())) >= 3]
for e1, e2 in combinations(sorted(xs), 2):
    if len(seen.get((e1, e2), ())) >= 2: cands += [{e1: a, e2: b} for a in xs[e1] for b in xs[e2] if a + b <= tot_max]
for t3 in combinations(sorted(xs), 3):
    if len(seen.get(t3, ())) >= 2: cands += [{t3[0]: a, t3[1]: b, t3[2]: c} for a in xs[t3[0]] for b in xs[t3[1]] for c in xs[t3[2]] if a + b + c <= tot_max]
LIM = {"Mn": 0.15, "Zn": 0.01}                                  # reported solubility limits (MnTe; ZnTe precipitates above about 0.01)
cands = [c for c in cands if all(c.get(e, 0) <= v + 1e-9 for e, v in LIM.items())]
cands = [{}] + cands; print("candidate hosts:", len(cands), "elements:", sorted(xs))
SCEN = {"none": (None, 0), "5% Cu2Te": ("Cu2Te", 0.05), "5% AgSbTe2": ("AgSbTe2", 0.05), "5% MnTe": ("MnTe", 0.05), "3% Bi2Te3": ("Bi2Te3", 0.03)}
host = lambda cc: "+".join(f"{k}{cc[k]:.3g}" for k in sorted(cc)) or "SnTe"
def parse(h): return {} if h == "SnTe" else {re.match(r"[A-Z][a-z]?", p).group(0): float(re.sub(r"^[A-Z][a-z]?", "", p)) for p in h.split("+")}
M30 = boot(30, targets=("ZT", "S", "logsig", "kappa"), seed0=100); M15 = M30[:15]          # boot(15) of s24c = first 15 of boot(30), same seeds
keys = [(i, sc) for i in range(len(cands)) for sc in SCEN]
F = np.array([feat(cands[i], TD, 1, *SCEN[sc]) for i, sc in keys]); P = np.array([m["ZT"].predict(F) for m in M15]).mean(0)
C = pd.DataFrame([dict(host=host(cands[i]), elements="+".join(sorted(cands[i])) or "SnTe", papers=len(seen.get(tuple(sorted(cands[i])), ())) if cands[i] else 0, scenario=sc, ZT=P[j])
                  for j, (i, sc) in enumerate(keys)])
RK = C[C.host != "SnTe"].sort_values("ZT", ascending=False).drop_duplicates("elements"); RK.head(12).to_csv(O + "search_ranking_873K.csv", index=False)
hosts = RK.head(7).host.tolist(); print("hosts at 873 K:", hosts); print(RK.head(10).round(3).to_string(index=False))
# ---------------- 2. Table 4 at 873 K with 30 models, calibrated intervals and exceedance frequencies (s29 rules)
rt = np.array(json.load(open("paper/results/v18/typical_residuals.json"))["typical_residuals_850_900"]); rr = np.array(json.load(open("paper/results/v18/review_residuals.json"))["review_residuals"])
q10, q90 = np.quantile(rt, [.1, .9]); r10, r90 = np.quantile(rr, [.1, .9]); P2 = lambda m, res: float(np.mean(m + res > 2.0))
pred = lambda Fs, t="ZT": np.array([m[t].predict(np.array(Fs)) for m in M30])
SOL = {"Mn": 0.15, "Zn": 0.01, "Cd": 0.03, "Hg": 0.03}; PHA = [(ph, f) for ph in ["AgSbTe2", "AgBiTe2", "Cu2Te"] for f in [0.03, 0.05, 0.07, 0.10]]
rows = []
for h in hosts:
    cc = parse(h); pt = pred([feat(cc, TD, 0)])[:, 0]; pa = pred([feat(cc, TD, 1, ph, f) for ph, f in PHA]); k = pa.mean(0).argmax()
    rows.append(dict(host=h, papers=int(C[C.host == h].papers.iloc[0]), above_solubility=",".join(e for e, v in cc.items() if e in SOL and v > SOL[e]),
                     typical=pt.mean(), typ_cal10=pt.mean() + q10, typ_cal90=pt.mean() + q90, typ_P2=P2(pt.mean(), rt),
                     agcu_phase=PHA[k][0], agcu_frac=PHA[k][1], agcu=pa[:, k].mean(), agcu_cal10=pa[:, k].mean() + r10, agcu_cal90=pa[:, k].mean() + r90, agcu_P2=P2(pa[:, k].mean(), rr)))
T4 = pd.DataFrame(rows).sort_values("agcu", ascending=False); pr = pred([feat({}, TD, 0)])[:, 0].mean()
T4.to_csv(O + "table4_873K.csv", index=False); json.dump(dict(pristine_typical_873=float(pr), q10_typical=q10, q90_typical=q90, q10_best=r10, q90_best=r90), open(O + "table4_873K_meta.json", "w"), indent=1)
pd.set_option("display.width", 250); print(T4.round(3).to_string(index=False)); print("pristine typical 873 K: %.3f" % pr)
