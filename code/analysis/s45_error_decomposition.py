"""Physical error decomposition of the physics route ZT_hat = f(eta_hat, B_hat).

For each doped record with a valid B (the records of Tables S13-S16) the error of the physics route against the reported ZT is
split exactly into
    e     = f(eta_hat, B_hat) - ZT_reported = e_eta + e_B + e_rep,
    e_eta = 1/2 [ f(eta_hat, B) - f(eta, B) + f(eta_hat, B_hat) - f(eta, B_hat) ]      (Shapley value of the eta error)
    e_B   = 1/2 [ f(eta, B_hat) - f(eta, B) + f(eta_hat, B_hat) - f(eta_hat, B) ]      (Shapley value of the B error)
    e_rep = f(eta, B) - ZT_reported   (= S^2 sigma T / kappa - ZT_reported: reporting/consistency term),
with eta and B derived from the sample's own S, sigma and kappa (single parabolic band) and eta_hat, B_hat the out-of-fold
predictions of s34 (five families, paper- and laboratory-grouped, 20 fold assignments; no model is refitted) or the core-trained
predictions for the 39 independent SnTe papers (as in s39). The mean squared error is split into E[e_eta^2], E[e_B^2], 2E[e_eta e_B]
and the terms involving e_rep, and each into a between-paper part (means of paper x temperature groups) and a within-paper part.
Sensitivities df/deta and df/dlnB are evaluated at the measured (eta, B). 95% intervals: cluster bootstrap over papers or
laboratories with a random fold assignment per resample (2000 resamples, seed 29)."""
import os, sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "paper/code")
from s34_physics_general import load, zt, O as O21, NREP, AU
O = "paper/results/v28/"; os.makedirs(O, exist_ok=True); NB = 2000
COMP = ["eta", "B", "rep"]; PAIRS = [(a, b) for i, a in enumerate(COMP) for b in COMP[i:]]

def components(eta, B, eh, Bh, y):
    f = zt(eta, B); fe = zt(eh, B); fb = zt(eta, Bh); fh = zt(eh, Bh)
    return dict(eta=0.5 * (fe - f + fh - fb), B=0.5 * (fb - f + fh - fe), rep=f - y, inter=fh - fe - fb + f, phys=f, pred=fh)

def sens(eta, B, h=0.01):
    return (zt(eta + h, B) - zt(eta - h, B)) / (2 * h), (zt(eta, B * np.exp(h)) - zt(eta, B * np.exp(-h))) / (2 * h)

def group_sums(E, grp, clus):
    """per cluster: n, sum of products e_a e_b (total) and between-paper sums n_g * mean_a * mean_b over paper x T groups."""
    df = pd.DataFrame({c: E[c] for c in COMP}); df["g"] = grp; df["k"] = clus
    gm = df.groupby("g")[COMP].transform("mean"); out = {}
    for a, b in PAIRS:
        df[f"T_{a}{b}"] = df[a] * df[b]; df[f"B_{a}{b}"] = gm[a] * gm[b]
    cols = [c for c in df.columns if c[:2] in ("T_", "B_")]
    s = df.groupby("k")[cols].sum(); s["n"] = df.groupby("k").size(); return s

def summarise(S):
    """shares from summed cluster statistics S (a Series of sums)."""
    n = S["n"]; E = {f"{a}{b}": S[f"T_{a}{b}"] / n for a, b in PAIRS}; Bt = {f"{a}{b}": S[f"B_{a}{b}"] / n for a, b in PAIRS}
    mse_model = E["etaeta"] + E["BB"] + 2 * E["etaB"]
    mse_tot = mse_model + E["reprep"] + 2 * E["etarep"] + 2 * E["Brep"]
    r = dict(MSE_total=mse_tot, MSE_model=mse_model, share_eta=E["etaeta"] / mse_model, share_B=E["BB"] / mse_model, share_cross=2 * E["etaB"] / mse_model, share_diff=(E["etaeta"] - E["BB"]) / mse_model,
             corr_eta_B=E["etaB"] / np.sqrt(E["etaeta"] * E["BB"]), share_rep_total=(E["reprep"] + 2 * E["etarep"] + 2 * E["Brep"]) / mse_tot,
             between_eta=Bt["etaeta"] / E["etaeta"], between_B=Bt["BB"] / E["BB"],
             between_model=(Bt["etaeta"] + Bt["BB"] + 2 * Bt["etaB"]) / mse_model,
             between_cross=2 * Bt["etaB"] / mse_model, within_cross=2 * (E["etaB"] - Bt["etaB"]) / mse_model)
    return r

def analyse(name, scheme, y, eta, logB, T, sids, clus, preds, m):
    """preds: list of (eta_hat, logB_hat) per fold assignment."""
    B = np.exp(np.where(m, logB, 0.0)); grp = pd.Series(sids).astype(str).values + "|" + T.astype(int).astype(str)
    fe, fB = sens(eta, B); stats, extra = [], []
    for eh, lbh in preds:
        E = components(eta[m], B[m], eh[m], np.exp(lbh[m]), y[m]); stats.append(group_sums(E, grp[m], clus[m]))
        de, dB = eh[m] - eta[m], lbh[m] - logB[m]
        sdT = lambda v: np.sqrt(np.mean([np.var(v[T[m] == t]) for t in np.unique(T[m])]))
        extra.append(dict(rmse_deta=np.sqrt(np.mean(de ** 2)), rmse_dlnB=np.sqrt(np.mean(dB ** 2)), sd_eta=sdT(eta[m]), sd_lnB=sdT(logB[m]),
                          nerr_eta=np.sqrt(np.mean(de ** 2)) / sdT(eta[m]), nerr_lnB=np.sqrt(np.mean(dB ** 2)) / sdT(logB[m]),
                          sens_eta=np.median(np.abs(fe[m])), sens_lnB=np.median(np.abs(fB[m])),
                          resp_eta=np.median(np.abs(fe[m])) * sdT(eta[m]), resp_lnB=np.median(np.abs(fB[m])) * sdT(logB[m]),
                          lin_eta=np.mean((fe[m] * de) ** 2), lin_B=np.mean((fB[m] * dB) ** 2), mean_abs_inter=np.mean(np.abs(E["inter"])),
                          rmse_rep=np.sqrt(np.mean(E["rep"] ** 2)), mean_e_eta=np.mean(E["eta"]), mean_e_B=np.mean(E["B"])))
    pt = pd.DataFrame([summarise(s.sum()) for s in stats]).mean().to_dict(); pt.update(pd.DataFrame(extra).mean().to_dict())
    rng = np.random.default_rng(29); U = np.array(sorted(set(clus[m]))); bt = []
    for b in range(NB if len(preds) > 1 else NB):
        s = stats[int(rng.integers(len(stats)))]; pick = rng.choice(U, len(U), replace=True)
        bt.append(summarise(s.reindex(pick).sum()))
    bt = pd.DataFrame(bt)
    for k in ["share_eta", "share_B", "share_cross", "share_diff", "corr_eta_B", "between_eta", "between_B", "between_model", "share_rep_total"]:
        pt[k + "_lo"], pt[k + "_hi"] = np.nanquantile(bt[k], [.025, .975])
    pt["P_share_B_gt_eta"] = float(np.mean(bt.share_B > bt.share_eta)); pt["P_cross_neg"] = float(np.mean(bt.share_cross < 0))
    row = dict(dataset=name, scheme=scheme, records=int(m.sum()), groups=len(U), **pt); print(name, scheme, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    return row

rows = []
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, _ = load(fam); Z = np.load(O21 + f"oof_{fam}.npz", allow_pickle=True); T = d["T"].values.astype(float); y = d.ZT.values
    eta, logB = Z["eta"], Z["logB"]; m = Z["dop"] & Z["okB"]; sids = d.SID.values.astype(str)
    km = {"paper": {s: s for s in sids}, "laboratory": {s: (AU[s][-1] if AU.get(s) else s) for s in sids}}
    for sn in (["paper", "laboratory"] if fam == "SnTe800" else ["paper"]):
        preds = [(Z[f"{sn}|{r}|eta"], Z[f"{sn}|{r}|lB"]) for r in range(NREP)]
        rows.append(analyse(fam, sn, y, eta, logB, T, sids, pd.Series(sids).map(km[sn]).values, preds, m))

# ---- 39 independent SnTe papers (models trained on the core papers, as in s39; three seeds averaged)
import r0_common as rc
from pymatgen.core import Composition
from s34_physics_general import mk
Oa = pd.read_pickle("work/extend/all_hosts.pkl"); Oa = Oa[Oa.host == "SnTe"].copy(); Oa["new"] = False
N = pd.read_pickle("work/extend/new_rows.pkl"); N = N[~N.anomalous].copy(); N["new"] = True
S = pd.concat([Oa.reset_index(drop=True), N[Oa.columns.tolist()].reset_index(drop=True)], ignore_index=True)
S.loc[S.SID.astype(str) == "51254", "formula"] = S.loc[S.SID.astype(str) == "51254", "formula"].str.replace("Gd", "Ge")
FR = {f: {str(k): v for k, v in Composition(f).fractional_composition.items()} for f in S.formula.unique()}
ELS = sorted({e for f in S.formula for e in FR[f]})
XS = np.c_[np.array([[FR[f].get(e, 0) for e in ELS] for f in S.formula]), S["T"].values]
S["doped"] = [len([k for k in FR[f] if k not in ("Sn", "Te")]) > 0 for f in S.formula]
full = S[["S", "logsig", "kappa", "ZT"]].notna().all(1).values
old = (~S.new.values) & (S.kind == "orig").values & full; new = S.new.values & full; Tv = S["T"].values.astype(float)
eta, muw, kL, Bq, _ = rc.spb(S.S.values, 10 ** S.logsig.values, S.kappa.values, Tv); okB = np.isfinite(Bq); logB = np.log(np.where(okB, Bq, np.nan))
def fitpred(yy, mm): return np.mean([mk(s).fit(XS[mm], yy[mm]).predict(XS[new]) for s in range(3)], 0)
pe = np.full(len(S), np.nan); pb = pe.copy(); pe[new] = fitpred(eta, old & okB); pb[new] = fitpred(logB, old & okB)
mI = new & S.doped.values & okB; sidsI = S.SID.values.astype(str)
rows.append(analyse("SnTe independent", "paper", S.ZT.values, eta, logB, Tv, sidsI, sidsI, [(pe, pb)], mI))
R = pd.DataFrame(rows); R.to_csv(O + "error_decomposition.csv", index=False)
pd.set_option("display.width", 250); print(R[["dataset", "scheme", "MSE_total", "share_eta", "share_B", "share_cross", "corr_eta_B", "between_eta", "between_B", "between_model", "share_rep_total", "nerr_eta", "nerr_lnB", "resp_eta", "resp_lnB"]].round(3).to_string(index=False))
