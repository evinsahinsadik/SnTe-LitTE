"""Box-Behnken response surface of the ZT model at 873 K (typical laboratory) with 100 instead of 30 paper-bootstrap models
(seed0 = 300 as in s24c, so the first 30 models are the published ones). A term is supported when its 5th-95th percentile excludes zero."""
import numpy as np, pandas as pd
src = open("paper/code/s24c_extended.py").read()
setup = src.split("# ------------------------------------------------------------------ 2. candidate search")[0].replace('O = "paper/results/v16/"', 'O = "paper/results/v38/tmp_"')
rsm = src.split("# ------------------------------------------------------------------ 3. Box-Behnken design on the model (873 K, typical laboratory)")[1].split("M30 = boot(")[0]
ns = {}; exec(compile(setup + rsm, "s24c_setup_rsm", "exec"), ns)
M = ns["boot"](100, targets=("ZT",), seed0=300); FB = ns["F_of"](ns["BBD"]); QX = ns["quad_X"](ns["BBD"]); TERMS = ns["TERMS"]
C = pd.DataFrame([dict(zip(TERMS, np.linalg.lstsq(QX, m["ZT"].predict(FB), rcond=None)[0])) for m in M])
rows = []
for n in [30, 100]:
    for k in TERMS:
        v = C[k].values[:n]; rows.append(dict(models=n, term=k, mean=v.mean(), q05=np.quantile(v, .05), q95=np.quantile(v, .95), supported=bool(np.quantile(v, .05) > 0 or np.quantile(v, .95) < 0)))
R = pd.DataFrame(rows); R.to_csv("paper/results/v38/rsm_100_models.csv", index=False)
pd.set_option("display.width", 200); print(R.round(4).to_string(index=False))
