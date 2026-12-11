"""M3. DopNet (Na et al., npj Comput. Mater. 7, 106, 2021) re-implemented on CPU following the public code
(github.com/ngs00/DopNet): host autoencoder (64-d latent) + dopant network, element features from mendeleev
(8 properties + first ionisation energy, standardised), dopant = element with amount <= 0.1 in the formula unit
(normalised so that the largest amount is 1), max 3 dopants, temperature appended to host features.
Training schedule shortened for CPU: AE 50 epochs (Adam 1e-3), DopNet 150 epochs (SGD 0.1, halved at 50/100), batch 128.
usage: python m3_dopnet.py FAMILY"""
import sys, json, warnings, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from pymatgen.core import Composition
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import scale
from scipy.stats import spearmanr
warnings.filterwarnings("ignore"); torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
fam = sys.argv[1]; R = f"paper/results/families/{fam}/"
sys.path.insert(0, "paper/code"); from m0_corrections import fix_gd
d = fix_gd(pd.read_pickle(R + "feats.pkl")); y = d.ZT.values.astype(np.float32)                                      # Gd -> Ge in SID 51254
TS = [300, 400, 500, 600]; cut = int(np.floor(np.quantile(d.year, 0.70)))

from mendeleev.fetch import fetch_table
from mendeleev import element
tb = fetch_table("elements")
# 'atomic_volume' was removed from recent mendeleev releases; molar volume = atomic weight / density is used instead
tb = tb.assign(atomic_volume=tb.atomic_weight / tb.density)
names = ["atomic_number", "period", "en_pauling", "covalent_radius_bragg", "electron_affinity", "atomic_volume", "atomic_weight", "fusion_heat"]
af = np.nan_to_num(tb[names].values.astype(float), posinf=0.0)[:100]
ie = np.array([[element(i + 1).ionenergies.get(1, 0)] for i in range(100)])
EF = scale(np.hstack([af, ie])); SYM = {s: i for i, s in enumerate(tb.symbol.values[:100])}
MAXD = 3
def feats(f):
    c = Composition(f).get_el_amt_dict(); mx = max(c.values()); c = {k: v / mx for k, v in c.items()}
    tot = sum(c.values()); host, w = [], np.zeros(EF.shape[1]); dops = []
    for e, r in c.items():
        v = EF[SYM[e]]
        if r <= 0.1: dops.append((r, np.hstack([np.log10(r), v])))
        else: w += r / tot * v; host.append(v)
    dops = sorted(dops, key=lambda t: -t[0])[:MAXD]
    D = np.zeros((MAXD, EF.shape[1] + 1))
    for i, (_, v) in enumerate(dops): D[i] = v
    H = np.vstack(host); return np.hstack([w, H.std(0), H.min(0), H.max(0)]), D
cache = {f: feats(f) for f in d.formula.unique()}
Hs = np.vstack([cache[f][0] for f in d.formula]); Ds = np.stack([cache[f][1] for f in d.formula])
Hs = np.hstack([Hs, scale(d[["T"]].values)]).astype(np.float32); Ds = Ds.astype(np.float32)

class AE(nn.Module):
    def __init__(s, n, z=64):
        super().__init__(); s.e1 = nn.Linear(n, 256); s.e2 = nn.Linear(256, z); s.d1 = nn.Linear(z, 256); s.d2 = nn.Linear(256, n)
    def enc(s, x): return F.leaky_relu(s.e2(F.leaky_relu(s.e1(x))))
    def forward(s, x): return s.d2(F.leaky_relu(s.d1(s.enc(x))))
class DopNet(nn.Module):
    def __init__(s, nh, nd):
        super().__init__(); s.h = nn.Linear(nh, 256); s.d = nn.Linear(nd, 256)
        s.f1 = nn.Linear((MAXD + 1) * 256, 512); s.f2 = nn.Linear(512, 16); s.f3 = nn.Linear(16, 1); s.dp = nn.Dropout(0.2)
    def forward(s, h, dd):
        a = F.relu(s.h(h)); b = F.relu(s.d(dd)).reshape(h.shape[0], -1)
        z = s.dp(F.relu(s.f1(torch.cat([a, b], 1)))); z = s.dp(F.relu(s.f2(z))); return s.f3(z)
def fit_predict(tr, te):
    Htr, Hte = torch.tensor(Hs[tr]), torch.tensor(Hs[te]); Dtr, Dte = torch.tensor(Ds[tr]), torch.tensor(Ds[te]); ytr = torch.tensor(y[tr]).view(-1, 1)
    ae = AE(Hs.shape[1]); opt = torch.optim.Adam(ae.parameters(), 1e-3, weight_decay=1e-5)
    for ep in range(50):
        for idx in torch.randperm(len(tr)).split(128):
            loss = F.mse_loss(ae(Htr[idx]), Htr[idx]); opt.zero_grad(); loss.backward(); opt.step()
    ae.eval()
    with torch.no_grad(): Ztr, Zte = ae.enc(Htr), ae.enc(Hte)
    m = DopNet(Ztr.shape[1], Ds.shape[2]); opt = torch.optim.SGD(m.parameters(), lr=0.1, weight_decay=1e-7)
    for ep in range(150):
        if ep in (50, 100):
            for g in opt.param_groups: g["lr"] *= 0.5
        m.train()
        for idx in torch.randperm(len(tr)).split(128):
            loss = F.l1_loss(m(Ztr[idx], Dtr[idx]), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): return m(Zte, Dte).numpy().ravel()
def splits(name):
    X0 = np.zeros((len(d), 1))
    if name == "random": return list(KFold(5, shuffle=True, random_state=0).split(X0))
    if name == "paper": return list(GroupKFold(5).split(X0, y, d.SID))
    if name == "dopant": return list(GroupKFold(5).split(X0, y, d.main_dop))
    return [(np.where(d.year <= cut)[0], np.where(d.year > cut)[0])]
rows, preds = [], {}
for sp in ["random", "paper", "temporal", "dopant"]:
    p = np.full(len(y), np.nan)
    for tr, te in splits(sp): p[te] = fit_predict(tr, te)
    m = ~np.isnan(p); r2T, spT = [], []
    for T in TS:
        mm = m & (d.n_extra.values > 0) & (d["T"].values == T)
        if mm.sum() > 10: r2T.append(r2_score(y[mm], p[mm])); spT.append(spearmanr(y[mm], p[mm])[0])
    rows.append(dict(family=fam, split=sp, features="DopNet (composition + T)", model="DopNet", n=int(m.sum()), R2=r2_score(y[m], p[m]),
                     MAE=mean_absolute_error(y[m], p[m]), R2_perT=np.mean(r2T), Spearman_perT=np.mean(spT)))
    preds[sp] = p; print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R + "dopnet.csv", index=False); pd.to_pickle(preds, R + "dopnet_preds.pkl")
