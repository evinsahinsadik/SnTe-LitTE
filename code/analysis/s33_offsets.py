"""Where do laboratory offsets sit? Share of the within-temperature variance of paper-grouped residuals that lies between papers
(paper means), for eta, log B and ZT (doped records with valid B), averaged over temperatures and 5 fold assignments."""
import json, numpy as np, pandas as pd
src = open("paper/code/s31_lab_physics.py").read(); exec(src.split("# ======================================================================= 2.")[0])
exec("TG = {}\n" + src.split("# ======================================================================= 2.")[1].split("rows = []")[0].split("TG = ")[1].split("\n", 1)[1])
eta, muw, kL, Bq, _ = rc.spb(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, Tv.astype(float)); okB = np.isfinite(Bq); logB = np.log(np.where(okB, Bq, np.nan))
out = []
for rep in range(5):
    F = folds_by({s: s for s in sids}, rep); P = {k: np.full(len(d), np.nan) for k in ["eta", "lB", "ZT"]}
    for tr, te in F:
        P["eta"][te] = mk(rep).fit(X[tr & okB], eta[tr & okB]).predict(X[te]); P["lB"][te] = mk(rep).fit(X[tr & okB], logB[tr & okB]).predict(X[te]); P["ZT"][te] = mk(rep).fit(X[tr], d.ZT.values[tr]).predict(X[te])
    m = dop & okB
    for name, y, p in [("eta", eta, P["eta"]), ("log B", logB, P["lB"]), ("ZT", d.ZT.values, P["ZT"])]:
        sh = []
        for T in TS:
            mm = m & (Tv == T)
            df = pd.DataFrame(dict(sid=d.SID.values[mm], r=(y - p)[mm])); g = df.groupby("sid").r
            n = g.size(); keep = n[n >= 2].index; df = df[df.sid.isin(keep)]
            if df.sid.nunique() < 5: continue
            tot = df.r.var(); within = df.groupby("sid").r.var().mean(); sh.append(max(0.0, 1 - within / tot))
        out.append(dict(rep=rep, quantity=name, between_paper_share=np.mean(sh)))
O_ = pd.DataFrame(out).groupby("quantity").between_paper_share.agg(["mean", "std"]).round(3); print(O_); O_.to_csv(O + "offset_shares.csv")
