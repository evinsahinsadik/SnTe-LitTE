"""Checks of Table 4, same models as s56 (30 paper-bootstrap ZT models, seed0 = 100):
(1) typical laboratory with the Table 4 second phase, paired dZT per model; (2) ranking stability of the leading candidates;
(3) 850 and 900 K against 873 K; (4) Liu et al. 2022 (only a review peak point) predicted with that record held out, and the
AgSbTe2 design effect with each of the three AgSbTe2 records omitted; (5) Sn+Te fraction of the design region and candidates."""
import json, re, numpy as np, pandas as pd
from pymatgen.core import Composition
src = open("paper/code/s24c_extended.py").read().split("# ------------------------------------------------------------------ 2. candidate search")[0]
src = src.replace('O = "paper/results/v16/"', 'O = "paper/results/v41/tmp_"')
ns = {}; exec(compile(src, "s24c_setup", "exec"), ns)
A, feat, X3, Y, mk, pid = ns["A"], ns["feat"], ns["X3"], ns["Y"], ns["mk"], ns["pid"]
O = "paper/results/v41/"
def boot(B, drop=(), seed0=100):
    keep = ~A.SID.isin(drop).values; out = []
    for b in range(B):
        bs = np.random.default_rng(seed0 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
        idx = np.where(A.SID.isin(w.index).values & keep)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
        out.append(mk(b).fit(X3[idx], Y["ZT"][idx], sample_weight=sw))
    return out
def parse(h): return {} if h == "SnTe" else {re.match(r"[A-Z][a-z]?", p).group(0): float(re.sub(r"^[A-Z][a-z]?", "", p)) for p in h.split("+")}
pred = lambda M, F: np.array([m.predict(np.array(F)) for m in M])          # models x rows
T4 = pd.read_csv("paper/results/v40/table4_873K.csv"); meta = json.load(open("paper/results/v40/table4_873K_meta.json"))
rt = np.array(json.load(open("paper/results/v18/typical_residuals.json"))["typical_residuals_850_900"]); rr = np.array(json.load(open("paper/results/v18/review_residuals.json"))["review_residuals"])
q10, q90 = np.quantile(rt, [.1, .9]); P2 = lambda m, res: float(np.mean(m + res > 2.0))
M30 = boot(30)
out = {}
# (1)-(3)
rows = []; TYP = {}; BEST = {}
VP = pd.DataFrame([dict(host="Mn0.1+Sb0.089", agcu_phase="AgSbTe2", agcu_frac=0.05)])          # matched validation pair (not ranked)
for r in pd.concat([T4, VP[~VP.host.isin(T4.host)]], ignore_index=True).itertuples():
    cc = parse(r.host)
    for T in (850, 873, 900):
        t0 = pred(M30, [feat(cc, T, 0)])[:, 0]; tp = pred(M30, [feat(cc, T, 0, r.agcu_phase, r.agcu_frac)])[:, 0]; bp = pred(M30, [feat(cc, T, 1, r.agcu_phase, r.agcu_frac)])[:, 0]
        if T == 873 and r.host in set(T4.host): TYP[r.host] = t0; BEST[r.host] = bp
        d = tp - t0
        rows.append(dict(host=r.host, T=T, phase=f"{r.agcu_phase} {100*r.agcu_frac:.0f}%", typical=t0.mean(), typical_phase=tp.mean(), typ_phase_cal10=tp.mean() + q10, typ_phase_cal90=tp.mean() + q90,
                         typ_phase_P2=P2(tp.mean(), rt), dZT=d.mean(), dZT_p10=np.quantile(d, .1), dZT_p90=np.quantile(d, .9), dZT_pos=float((d > 0).mean()), best=bp.mean()))
R = pd.DataFrame(rows); R.to_csv(O + "table4_checks.csv", index=False)
assert np.allclose(R[R["T"] == 873].set_index("host").typical.loc[T4.host].values, T4.typical.values, atol=1e-4)   # same models as s56
hosts = list(T4.host)
for name, D in (("typical", TYP), ("best", BEST)):
    MM = np.array([D[h] for h in hosts])                                        # hosts x models
    top = pd.Series(np.array(hosts)[MM.argmax(0)]).value_counts() / MM.shape[1]
    srt = np.argsort(-MM.mean(1)); a, b, c = srt[:3]
    out[f"rank_{name}"] = dict(top1_share={k: float(v) for k, v in top.items()}, order=[hosts[i] for i in srt],
                               first_beats_second=float((MM[a] > MM[b]).mean()), first_beats_third=float((MM[a] > MM[c]).mean()))
from scipy.stats import spearmanr
for col in ("typical", "best"):
    w = R[R.host.isin(T4.host)].pivot(index="host", columns="T", values=col)
    out[f"rank_corr_{col}"] = {"850_vs_873": float(spearmanr(w[850], w[873])[0]), "900_vs_873": float(spearmanr(w[900], w[873])[0]),
                               "range_850_900": {h: [float(w.loc[h, 850]), float(w.loc[h, 873]), float(w.loc[h, 900])] for h in w.index}}
# (4) Liu et al. 2022 and the AgSbTe2 records
LIU = "R:10.1002/adfm.202209980"; AGS = ["R:10.1002/adfm.202209980", "R:10.1016/j.mtphys.2021.100505", "R:10.1021/acs.chemmater.2c03290"]
LH = {"Sn": 0.87, "Mn": 0.08, "Sb": 0.08}                 # reported host of Liu et al., with its Sn excess
fl = feat(LH, 873, 1, "AgSbTe2", 0.05); ctr = lambda f: feat({"Mn": 0.12, "Sb": 0.06}, 873, 0, "AgSbTe2", f) if f else feat({"Mn": 0.12, "Sb": 0.06}, 873, 0)
def design_effect(M): return float((pred(M, [ctr(0.05)])[:, 0] - pred(M, [ctr(0)])[:, 0]).mean())
liu_in = pred(M30, [fl])[:, 0].mean()
res = dict(measured=1.80, with_record=float(liu_in), design_effect_all=design_effect(M30))
for drop in [[LIU], AGS[1:2], AGS[2:3], AGS]:
    M = boot(30, drop=drop); k = "+".join(s.split("/")[-1] for s in drop)
    res[f"drop_{k}"] = dict(liu_pred=float(pred(M, [fl])[:, 0].mean()), design_effect=design_effect(M))
lp = res[f"drop_{LIU.split('/')[-1]}"]["liu_pred"]
res["liu_heldout_cal80"] = [lp + float(np.quantile(rr, .1)), lp + float(np.quantile(rr, .9))]
# matched host and composite of Liu et al. (their Figure 7a: about 1.4 without and 1.8 with 5 mol% AgSbTe2), Liu record held out
MH = boot(30, drop=[LIU]); pair = {}
for lab, rv_ in (("typical", 0), ("best_sample", 1)):
    h_ = pred(MH, [feat(LH, 873, rv_)])[:, 0]; c_ = pred(MH, [feat(LH, 873, rv_, "AgSbTe2", 0.05)])[:, 0]; g_ = c_ - h_
    pair[lab] = dict(host=float(h_.mean()), composite=float(c_.mean()), gain=float(g_.mean()), gain_p10=float(np.quantile(g_, .1)), gain_p90=float(np.quantile(g_, .9)), gain_pos=float((g_ > 0).mean()))
res["liu_matched_pair_heldout"] = pair; res["liu_reported_fig7a"] = dict(host=1.4, composite=1.8, gain=0.4)
out["liu_and_agsbte2"] = res
# (5) Sn+Te fraction (whole composite, as in the inclusion rule)
def snte(cc, ph=None, f=0.0):
    tot = sum(cc.values()); h = {"Sn": 1 - tot, "Te": 1.0}; h.update(cc); c = Composition(h)
    if ph: c = c * (1 - f) + Composition(ph) * f
    d = c.fractional_composition.as_dict(); return d.get("Sn", 0) + d.get("Te", 0)
grid = [(mn, sb, f) for mn in np.linspace(.09, .15, 9) for sb in np.linspace(.03, .09, 9) for f in np.linspace(0, .10, 9)]
fr_ = np.array([snte({"Mn": mn, "Sb": sb}, "AgSbTe2", f) for mn, sb, f in grid])
out["snte_fraction"] = dict(design_min=float(fr_.min()), design_share_below_085=float((fr_ < 0.85).mean()),
                           design_center_5pct=snte({"Mn": .12, "Sb": .06}, "AgSbTe2", .05), design_corner_10pct=snte({"Mn": .15, "Sb": .09}, "AgSbTe2", .10),
                           max_f_inside_at_center=float(max(f for f in np.linspace(0, .1, 101) if snte({"Mn": .12, "Sb": .06}, "AgSbTe2", f) >= .85)),
                           table4={r.host: snte(parse(r.host), r.agcu_phase, r.agcu_frac) for r in T4.itertuples()})
out["n_best_residual_papers"] = int(len(rr))
json.dump(out, open(O + "table4_checks.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250); print(R[R["T"] == 873].round(3).to_string(index=False)); print(json.dumps(out, indent=1, default=float)[:4000])
