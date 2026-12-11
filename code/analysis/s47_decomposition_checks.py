"""Checks of the physical error decomposition (s45).

(1) Cross term: 2E[e_eta e_B] = 2Cov(e_eta, e_B) + 2E[e_eta]E[e_B]; both parts and the centred (Pearson) correlation.
(2) Shapley decomposition of the MSE itself (value function v(S) = MSE when the quantities in S are predicted and the others measured):
    phi_eta = 1/2[v(eta) - v(0) + v(eta,B) - v(B)], phi_B = 1/2[v(B) - v(0) + v(eta,B) - v(eta)], phi_eta - phi_B = v(eta) - v(B),
    i.e. the oracle contrast expressed in MSE; shares are phi / (phi_eta + phi_B).
(3) Paper weighting: every paper contributes the same total weight (record weights 1/n_paper).
(4) Common temperature range: SnTe (core and independent papers) evaluated at 300-600 K, the range of the other families.
(5) Scattering assumption of the single-band model: eta and B re-derived and the eta and log B models retrained for neutral-impurity
    (lambda = 1/2) and ionised-impurity (lambda = 2) scattering, tau ~ E^(lambda - 1/2); paper grouping, fold assignments 0-4, compared
    with acoustic-phonon scattering on the same five assignments (stored out-of-fold predictions of s34).
95% intervals: cluster bootstrap over papers (laboratories for the laboratory scheme), one fold assignment drawn per resample
(2000 resamples, seed 29). Run from the workspace root (see RUN_ORDER.md)."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
os.chdir(os.environ.get("SNTE_ROOT", os.getcwd())); sys.path.insert(0, "paper/code")
import r0_common as rc
from s34_physics_general import load, zt as zt0, mk, folds_by, O as O21, NREP, AU
O = "paper/results/v29/"; os.makedirs(O, exist_ok=True); NB = 2000; NR_SC = 5

# ---------------- generalised single parabolic band (as in s27), on the grid of r0_common
def tables(lam):
    if lam == 0.0: return rc._s, rc._l, rc._F0
    F = {j: np.array([rc._Fj(j, x) for x in rc.ETA]) for j in (lam, lam + 1, lam + 2)}
    Fl, Fl1, Fl2 = F[lam], F[lam + 1], F[lam + 2]
    s = (2 + lam) * Fl1 / ((1 + lam) * Fl) - rc.ETA
    l = ((1 + lam) * (3 + lam) * Fl * Fl2 - (2 + lam) ** 2 * Fl1 ** 2) / ((1 + lam) ** 2 * Fl ** 2)
    return s, l, (1 + lam) * Fl
def spb_l(S, sig_Scm, kap, T, tab):
    s, l, G = tab; eta = np.interp(-np.abs(S) / rc.KE, -s, rc.ETA); g = np.interp(eta, rc.ETA, G); sig = np.asarray(sig_Scm) * 100
    L = np.interp(eta, rc.ETA, l) * (rc.KE * 1e-6) ** 2; kL = np.asarray(kap) - L * sig * T
    B = np.where(kL > 0.05, (rc.KE * 1e-6) ** 2 * (sig / g) * T / np.maximum(kL, 0.05), np.nan); return eta, B
def zt_l(eta, B, tab):
    s, l, G = tab; ss = np.interp(eta, rc.ETA, s); ll = np.interp(eta, rc.ETA, l); g = np.interp(eta, rc.ETA, G); return ss ** 2 * g * B / (1 + ll * g * B)

# ---------------- statistics from cluster sums
C = ["eta", "B", "rep"]; PAIRS = [(a, b) for i, a in enumerate(C) for b in C[i:]]
def record_terms(f, eta, B, eh, Bh, y):
    f00 = f(eta, B); fe = f(eh, B); fb = f(eta, Bh); fh = f(eh, Bh)
    E = dict(eta=0.5 * (fe - f00 + fh - fb), B=0.5 * (fb - f00 + fh - fe), rep=f00 - y)
    V = dict(v0=(f00 - y) ** 2, ve=(fe - y) ** 2, vB=(fb - y) ** 2, vh=(fh - y) ** 2)        # MSE game: squared errors of the four corners
    return E, V
def cluster_sums(E, V, w, grp, clus):
    df = pd.DataFrame({k: v * w for k, v in E.items()}); df["w"] = w; df["k"] = clus; df["g"] = grp
    for a, b in PAIRS: df[f"T_{a}{b}"] = E[a] * E[b] * w
    for k, v in V.items(): df[k] = v * w
    gm = pd.DataFrame({k: v for k, v in E.items()}).assign(g=grp, w=w)
    num = gm[["eta", "B"]].mul(gm.w, axis=0).groupby(gm.g).transform("sum"); den = gm.groupby("g").w.transform("sum")
    me, mb = num["eta"] / den, num["B"] / den
    df["BW_etaeta"] = me * me * w; df["BW_BB"] = mb * mb * w; df["BW_etaB"] = me * mb * w
    return df.drop(columns=["g"]).groupby("k").sum()
def stats(S):
    n = S["w"]; m = {a: S[a] / n for a in ("eta", "B")}; E = {f"{a}{b}": S[f"T_{a}{b}"] / n for a, b in PAIRS}
    mse = E["etaeta"] + E["BB"] + 2 * E["etaB"]; cov = E["etaB"] - m["eta"] * m["B"]
    var_e, var_b = E["etaeta"] - m["eta"] ** 2, E["BB"] - m["B"] ** 2
    v = {k: S[k] / n for k in ("v0", "ve", "vB", "vh")}
    pe = 0.5 * (v["ve"] - v["v0"] + v["vh"] - v["vB"]); pb = 0.5 * (v["vB"] - v["v0"] + v["vh"] - v["ve"])
    bw = (S["BW_etaeta"] + S["BW_BB"] + 2 * S["BW_etaB"]) / n
    return dict(MSE_model=mse, share_eta=E["etaeta"] / mse, share_B=E["BB"] / mse, share_cross=2 * E["etaB"] / mse, share_diff=(E["etaeta"] - E["BB"]) / mse,
                cross_cov=2 * cov / mse, cross_mean=2 * m["eta"] * m["B"] / mse, corr_pearson=cov / np.sqrt(var_e * var_b),
                corr_uncentred=E["etaB"] / np.sqrt(E["etaeta"] * E["BB"]), mean_e_eta=m["eta"], mean_e_B=m["B"],
                mse_shap_eta=pe / (pe + pb), mse_shap_B=pb / (pe + pb), mse_shap_diff=(pe - pb) / (pe + pb), mse_shap_diff_abs=pe - pb,
                between_model=bw / mse)
KEYS = ["share_eta", "share_B", "share_cross", "share_diff", "cross_cov", "cross_mean", "corr_pearson", "mse_shap_eta", "mse_shap_B", "mse_shap_diff", "between_model"]
def analyse(name, variant, scheme, f, y, eta, B, Tv, sids, clus, preds, m, weight="record"):
    grp = pd.Series(sids).astype(str).values + "|" + Tv.astype(int).astype(str)
    w = np.ones(m.sum()) if weight == "record" else 1.0 / pd.Series(sids[m]).map(pd.Series(sids[m]).value_counts()).values
    sums = []
    for eh, lbh in preds:
        E, V = record_terms(f, eta[m], B[m], eh[m], np.exp(lbh[m]), y[m]); sums.append(cluster_sums(E, V, w, grp[m], clus[m]))
    pt = pd.DataFrame([stats(s.sum()) for s in sums]).mean().to_dict()
    rng = np.random.default_rng(29); U = np.array(sorted(set(clus[m]))); bt = []
    for b in range(NB):
        s = sums[int(rng.integers(len(sums)))]; bt.append(stats(s.reindex(rng.choice(U, len(U), replace=True)).sum()))
    bt = pd.DataFrame(bt)
    for k in KEYS: pt[k + "_lo"], pt[k + "_hi"] = np.nanquantile(bt[k], [.025, .975])
    pt["P_eta_gt_B"] = float(np.mean(bt.share_diff > 0)); pt["P_mse_eta_gt_B"] = float(np.mean(bt.mse_shap_diff > 0))
    row = dict(dataset=name, variant=variant, scheme=scheme, weight=weight, records=int(m.sum()), groups=len(U), folds=len(preds), **pt)
    print(name, variant, scheme, weight, {k: round(row[k], 3) for k in ["share_eta", "share_B", "share_cross", "share_diff", "share_diff_lo", "share_diff_hi", "mse_shap_eta", "mse_shap_B", "mse_shap_diff_lo", "mse_shap_diff_hi", "cross_cov", "cross_mean"]}, flush=True)
    return row

def main():
    rows = []; TAB = {0.0: tables(0.0)}
    for lam in (0.5, 2.0): TAB[lam] = tables(lam)
    for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
        d, EL = load(fam); Z = np.load(O21 + f"oof_{fam}.npz", allow_pickle=True); Tv = d["T"].values.astype(float); y = d.ZT.values
        eta, logB = Z["eta"], Z["logB"]; B = np.exp(np.where(Z["okB"], logB, 0.0)); dop = Z["dop"]; m = dop & Z["okB"]; sids = d.SID.values.astype(str)
        lab = pd.Series(sids).map(lambda s: AU[s][-1] if AU.get(s) else s).values
        f0 = lambda e, b: zt0(e, b)
        for sn in (["paper", "laboratory"] if fam == "SnTe800" else ["paper"]):
            clus = sids if sn == "paper" else lab; preds = [(Z[f"{sn}|{r}|eta"], Z[f"{sn}|{r}|lB"]) for r in range(NREP)]
            rows.append(analyse(fam, "baseline", sn, f0, y, eta, B, Tv, sids, clus, preds, m))
            rows.append(analyse(fam, "paper-weighted", sn, f0, y, eta, B, Tv, sids, clus, preds, m, weight="paper"))
            if fam == "SnTe800": rows.append(analyse(fam, "300-600 K", sn, f0, y, eta, B, Tv, sids, clus, preds, m & (Tv <= 600)))
        # scattering variants: paper grouping, fold assignments 0..NR_SC-1
        preds = [(Z[f"paper|{r}|eta"], Z[f"paper|{r}|lB"]) for r in range(NR_SC)]
        rows.append(analyse(fam, "acoustic, 5 assignments", "paper", f0, y, eta, B, Tv, sids, sids, preds, m))
        X = d[EL + ["T"]].values; km = {s: s for s in sorted(set(sids))}
        for lam, nm in [(0.5, "neutral impurity, 5 assignments"), (2.0, "ionised impurity, 5 assignments")]:
            el, Bl = spb_l(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, Tv, TAB[lam]); okl = np.isfinite(Bl); lBl = np.log(np.where(okl, Bl, np.nan))
            if lam == 0.5: print(fam, "check lambda tables: records with valid B", int(okl.sum()), "of", len(d), flush=True)
            P = []
            for rep in range(NR_SC):
                pe, pb = np.full(len(d), np.nan), np.full(len(d), np.nan)
                for tr, te in folds_by(d, km, rep):
                    pe[te] = mk(rep).fit(X[tr & okl], el[tr & okl]).predict(X[te]); pb[te] = mk(rep).fit(X[tr & okl], lBl[tr & okl]).predict(X[te])
                P.append((pe, pb))
            fl = (lambda tab: (lambda e, b: zt_l(e, b, tab)))(TAB[lam])
            rows.append(analyse(fam, nm, "paper", fl, y, el, np.exp(np.where(okl, lBl, 0.0)), Tv, sids, sids, P, dop & okl))
    # check: the lambda = 0 tables of this script reproduce the stored eta and log B
    d, _ = load("SnTe800"); Z = np.load(O21 + "oof_SnTe800.npz", allow_pickle=True)
    e0, B0 = spb_l(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, d["T"].values.astype(float), TAB[0.0]); ok = np.isfinite(B0)
    print("acoustic re-derivation, max |d eta| %.2e, max |d log B| %.2e" % (np.nanmax(np.abs(e0 - Z["eta"])), np.nanmax(np.abs(np.log(B0[ok]) - Z["logB"][ok]))), flush=True)

    # ---------------- 39 independent SnTe papers (core-trained models as in s45), all temperatures and 300-600 K
    from pymatgen.core import Composition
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
    mI = new & S.doped.values & okB; sI = S.SID.values.astype(str); BI = np.exp(np.where(okB, logB, 0.0))
    for var, mm in [("baseline", mI), ("300-600 K", mI & (Tv <= 600))]:
        rows.append(analyse("SnTe independent", var, "paper", lambda e, b: zt0(e, b), S.ZT.values, eta, BI, Tv, sI, sI, [(pe, pb)], mm))
    rows.append(analyse("SnTe independent", "paper-weighted", "paper", lambda e, b: zt0(e, b), S.ZT.values, eta, BI, Tv, sI, sI, [(pe, pb)], mI, weight="paper"))
    R = pd.DataFrame(rows); R.to_csv(O + "decomposition_checks.csv", index=False)
    pd.set_option("display.width", 250)
    print(R[["dataset", "variant", "scheme", "weight", "records", "share_eta", "share_B", "share_cross", "share_diff_lo", "share_diff_hi", "mse_shap_eta", "mse_shap_diff_lo", "mse_shap_diff_hi", "cross_cov", "cross_mean", "corr_pearson"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main()
