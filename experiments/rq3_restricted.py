"""RQ3: over-splitting on manifolds when only centroid/linkage/spectral
candidates exist (pilot setting) and whether the ID-matched reference or
extended scales fix it. Usage: python experiments/rq3_restricted.py dev"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from ncm import analysis as A
split = sys.argv[1]
ALG = ("kmeans", "ward", "spectral")
rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "results", "raw", split, "*.pkl"))):
    res = A.load(p)
    if res["K_true"] == 1:
        continue
    fam = os.path.basename(p).split("__")[1]
    r = A.restrict(res, ALG, kmax=8)
    orc = np.nanmax(np.where(r["ok"], r["ari"], np.nan))
    d = dict(dataset=os.path.basename(p)[:-4], family=fam)
    for name, kw in [("uniform", dict(ref="uniform")), ("idmatch", dict(ref="idmatch")),
                     ("gaussian", dict(ref="gaussian")),
                     ("uniform_extscales", dict(ref="uniform", scales=tuple(res["scales"])))]:
        if kw["ref"] not in res["ref"]:
            continue
        s = A.select_nc(r, test="none", tau=0.95, **kw)[0]
        d[name] = orc - r["ari"][s]
        d[name + "_K"] = int(r["Keff"][s])
    rows.append(d)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", f"rq3_restricted_{split}.csv"), index=False)
cols = [c for c in df.columns if c not in ("dataset", "family") and not c.endswith("_K")]
print(df.groupby("family")[cols].mean().round(3))
print(df[cols].mean().round(3))
print(df[df.family == "moons"][["dataset"] + [c for c in df.columns if c.endswith("_K")]])
