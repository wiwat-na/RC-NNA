"""Revision R13: sensitivity of baseline comparisons to noise handling.
Primary protocol treats DBSCAN/HDBSCAN noise as singletons, which makes
DuNN_25 / WCNN_25 undefined (-inf by design) for those candidates.  Here the
density-based candidates are replaced, for the baselines, by versions in which
each noise point joins the cluster of its nearest non-noise point; scores and
ARI are recomputed for these, and regret is measured against the best ARI over
the union of both candidate versions (for every method, RC-NNA included)."""
import os, sys, glob, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.spatial.distance import squareform, pdist
from sklearn.metrics import adjusted_rand_score
from joblib import Parallel, delayed
from ncm import core, candidates as C, baselines as B, data as D, analysis as A

DENS = ("dbscan", "hdbscan")
BASES = ["silhouette", "davies_bouldin", "calinski_harabasz", "dunn", "dunn_nn", "wcnn",
         "dbcv", "dsi", "s_dbw", "modularity"]


def reassign(X, l):
    l = np.asarray(l).copy()
    noise = l < 0
    if noise.all() or not noise.any():
        return l
    from scipy.spatial import cKDTree
    t = cKDTree(X[~noise]); _, j = t.query(X[noise])
    l[noise] = l[~noise][j]
    return l


def one(p):
    r = A.load(p)
    name = os.path.basename(p)[:-4]; parts = name.split("__")
    if r["K_true"] == 1:
        return None
    if parts[0] == "syn":
        X, y = D.synthetic(parts[1], int(parts[2]), int(parts[3])); seed = int(parts[3])
    else:
        X, y = D.benchmark(parts[1].replace("-", "/", 1), os.path.join(ROOT, "data", "raw")); seed = 0
    X = D.preprocess(X)
    N = core.knn_index(X, 40)
    idx = [i for i, s in enumerate(r["specs"]) if s["algo"] in DENS]
    L = C.run_grid(X, N, [r["specs"][i] for i in idx], seed=seed)
    Dm = squareform(pdist(X))
    sc = {b: r["base"][b].copy() for b in BASES}
    sc["cvnn_sep"] = r["base"]["cvnn_sep"].copy(); sc["cvnn_com"] = r["base"]["cvnn_com"].copy()
    ari = r["ari"].copy(); ok = r["ok"].copy(); ari_new = np.full(len(ari), np.nan)
    for i, l in zip(idx, L):
        if l is None:
            continue
        l2 = reassign(X, l)
        if C.n_clusters(l2) < 2:
            ok[i] = False; continue
        b = B.all_baselines(X, l2, Dm, N)
        for k in sc:
            sc[k][i] = b[k]
        ari_new[i] = adjusted_rand_score(y, l2); ok[i] = True
    oracle = np.nanmax(np.r_[r["ari"], ari_new])
    rows = []
    for m in BASES + ["cvnn"]:
        if m == "cvnn":
            v = sc["cvnn_sep"] / np.nanmax(sc["cvnn_sep"]) + sc["cvnn_com"] / np.nanmax(sc["cvnn_com"])
            v = -v
        else:
            v = sc[m]
        v = np.where(ok, v, np.nan)
        j = int(np.nanargmax(v)) if np.isfinite(v).any() else -1
        a = 0.0 if j < 0 else (ari_new[j] if j in idx and np.isfinite(ari_new[j]) else ari[j])
        rows.append(dict(dataset=name, method=m, regret=oracle - a))
    s = A.select_nc(r, "uniform")[0]
    rows.append(dict(dataset=name, method="NC_combined", regret=oracle - (0.0 if s < 0 else ari[s])))
    return rows


if __name__ == "__main__":
    paths = sorted(glob.glob(os.path.join(ROOT, "results/raw/test/*.pkl")) +
                   glob.glob(os.path.join(ROOT, "results/raw/bench/*.pkl")))
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    out = Parallel(n_jobs=nj, verbose=2)(delayed(one)(p) for p in paths)
    df = pd.DataFrame([x for o in out if o for x in o])
    df["split"] = np.where(df.dataset.str.startswith("syn"), "test", "bench")
    df.to_csv(os.path.join(ROOT, "results/baseline_noise_sensitivity.csv"), index=False)
    t = df[df.split == "test"].copy(); t["unit"] = t.dataset.str.rsplit("__", n=1).str[0]
    s1 = t.groupby(["method", "unit"]).regret.mean().groupby("method").mean()
    s2 = df[df.split == "bench"].groupby("method").regret.mean()
    print(pd.DataFrame(dict(synthetic=s1, bench=s2)).sort_values("bench").round(3))
