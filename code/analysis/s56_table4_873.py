"""Table 4 candidate search repeated at 873 K (same rules as s24c section 2 + s29 section 3, only the temperature changed), and frozen
typical-laboratory predictions for the selected candidates at 300-600 K and 873 K (S, log10 sigma, kappa, ZT) with intervals calibrated on
paper-grouped residuals at each temperature. The s24c setup is executed with its output folder redirected (no frozen file is touched)."""
import json, re, hashlib, numpy as np, pandas as pd
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers
from itertools import combinations
src = open("paper/code/s24c_extended.py").read().split("# ------------------------------------------------------------------ 2. candidate search")[0]
src = src.replace('O = "paper/results/v16/"', 'O = "paper/results/v40/tmp_"')
ns = {}; exec(compile(src, "s24c_setup", "exec"), ns)
A, feat, boot, X3, Y, mk, ELS = ns["A"], ns["feat"], ns["boot"], ns["X3"], ns["Y"], ns["mk"], ns["ELS"]
O = "paper/results/v40/"; TD = 873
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
# ---------------- 3. paper-grouped residual quantiles per temperature (5 folds x 10 bootstrap models per fold, doped measured records)
Tv = A["T"].values; ev = (A.nd.values > 0) & (A.src != "review").values; PIDA = arch(A.SID.unique()); pid = np.array(sorted(PIDA))
gmap = dict(zip(pid, np.random.default_rng(0).permutation(len(pid)) % 5)); g = A.SID.map(gmap).values
TG = {300: Tv == 300, 400: Tv == 400, 500: Tv == 500, 600: Tv == 600, 873: (Tv >= 850)}
RES = {t: {T: [] for T in TG} for t in ["ZT", "S", "logsig", "kappa"]}
for k in range(5):
    te = g == k; trp = train_papers(PIDA, gmap, k); Pk = {t: [] for t in RES}
    for b in range(10):
        bs = np.random.default_rng(5000 + 10 * k + b).choice(trp, len(trp), replace=True); w = pd.Series(bs).value_counts()
        idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
        for t in RES: Pk[t].append(mk(b).fit(X3[idx], Y[t][idx], sample_weight=sw).predict(X3[te]))
    for t in RES:
        p = np.mean(Pk[t], 0); y = Y[t][te]
        for T, m in TG.items(): RES[t][T] += list((y - p)[(m & ev)[te]])
QT = pd.DataFrame([dict(target=t, T=T, n=len(v), q10=np.quantile(v, .1), q90=np.quantile(v, .9)) for t in RES for T, v in RES[t].items()])
QT.loc[(QT.target == "ZT") & (QT["T"] == 873), ["q10", "q90", "n"]] = [q10, q90, len(rt)]     # ZT at 873 K: the residual set used for Table 4
QT.to_csv(O + "residual_quantiles_by_T.csv", index=False); print(QT.round(3).to_string(index=False))
# ---------------- 4. frozen typical-laboratory predictions for the Table 4 set (with and without its second phase) and pristine SnTe
FR = []
sets = [("SnTe", {}, None, 0.0)] + [(r.host, parse(r.host), None, 0.0) for r in T4.itertuples()] + [(r.host, parse(r.host), r.agcu_phase, r.agcu_frac) for r in T4.itertuples()]
VP = "Mn0.1+Sb0.089"                                             # matched validation pair within the solubility limits (Sn0.811Mn0.100Sb0.089Te, 0 and 5 mol% AgSbTe2)
if VP not in set(T4.host): sets += [(VP, parse(VP), None, 0.0), (VP, parse(VP), "AgSbTe2", 0.05)]
for h, cc, ph, f in sets:
    for T in [300, 400, 500, 600, 873]:
        row = dict(host=h, second_phase=(f"{ph} {100 * f:.0f} mol%" if ph else "none"), T=T)
        for t in ["S", "logsig", "kappa", "ZT"]:
            m = pred([feat(cc, T, 0, ph, f)], t)[:, 0].mean(); q = QT[(QT.target == t) & (QT["T"] == T)].iloc[0]
            row[t] = m; row[t + "_cal10"] = m + q.q10; row[t + "_cal90"] = m + q.q90
        FR.append(row)
FZ = pd.DataFrame(FR); FZ.to_csv(O + "frozen_predictions_table4_set.csv", index=False)
print(FZ[FZ["T"].isin([600, 873])][["host", "second_phase", "T", "ZT", "ZT_cal10", "ZT_cal90"]].round(3).to_string(index=False))
