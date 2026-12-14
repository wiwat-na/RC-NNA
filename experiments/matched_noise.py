"""Revision 2, R14: matched noise-handling sensitivity analysis.
Two protocols, each applied to EVERY method (RC-NNA included) and with its own
oracle:
  S (singleton, primary): DBSCAN/HDBSCAN noise points are singleton clusters.
  A (reassigned): each noise point joins the cluster of its nearest non-noise
     point (Euclidean, preprocessed space; ties -> lowest index returned by the
     k-d tree).  An all-noise labelling has no non-noise point and stays a
     K<2 (invalid) run.  For RC-NNA the same reassignment is applied to the
     density-based candidates on every reference member (uniform reference,
     R=50, regenerated with the frozen seeds), so the pool stays symmetric.
Only the 8 density-based candidates differ between the protocols.
Per data set, results/raw/noise_A/<name>.npz caches the protocol-A arrays.
Writes results/matched_noise_selections.csv and results/matched_noise_summary.csv.
Usage: python experiments/matched_noise.py [n_jobs]"""
import os, sys, glob
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import squareform, pdist
from sklearn.metrics import adjusted_rand_score
from joblib import Parallel, delayed
from ncm import core, candidates as C, baselines as B, data as D, analysis as A, runner

DENS = ("dbscan", "hdbscan")
CACHE = os.path.join(ROOT, "results", "raw", "noise_A")


def reassign(X, l):
    l = np.asarray(l).copy()
    noise = l < 0
    if noise.all() or not noise.any():
        return l
    _, j = cKDTree(X[~noise]).query(X[noise])
    l[noise] = l[~noise][j]
    return l


def load_xy(name):
    parts = name.split("__")
    if parts[0] == "syn":
        X, y = D.synthetic(parts[1], int(parts[2]), int(parts[3])); seed = int(parts[3])
    else:
        X, y = D.benchmark(parts[1].replace("-", "/", 1), os.path.join(ROOT, "data", "raw")); seed = 0
    return D.preprocess(X), y, seed


def compute(p):
    name = os.path.basename(p)[:-4]
    out = os.path.join(CACHE, name + ".npz")
    if os.path.exists(out):
        return out
    r = A.load(p)
    X, y, seed = load_xy(name)
    scales = tuple(r["scales"]); kmax = max(scales); n = len(X)
    idx = [i for i, s in enumerate(r["specs"]) if s["algo"] in DENS]
    sub = [r["specs"][i] for i in idx]
    N = core.knn_index(X, kmax)
    L = C.run_grid(X, N, sub, seed=seed)
    Dm = squareform(pdist(X))
    kap, Keff, ari, lw, base = [], [], [], [], []
    for l in L:
        if l is None:
            kap.append(np.full(len(scales), np.nan)); Keff.append(0); ari.append(np.nan); lw.append(np.nan)
            base.append(None); continue
        l2 = reassign(X, l)
        K2 = C.n_clusters(l2); Keff.append(K2)
        kap.append(runner._kprof(N, l2, scales))
        ari.append(adjusted_rand_score(y, l2) if K2 >= 2 else np.nan)
        lw.append(B.log_wss(X, core.clean_labels(l2)) if K2 >= 2 else np.nan)
        base.append(B.all_baselines(X, l2, Dm, N) if K2 >= 2 else None)
    keys = sorted(r["base"].keys())
    bA = np.array([[b[k] if b else np.nan for k in keys] for b in base])
    # references: regenerate the uniform pool exactly as runner.run_dataset
    rng = np.random.default_rng(1000 + seed)
    Rt = r["ref"]["uniform"]["kap"].shape[0]
    kR, KR, lwR, bad = [], [], [], 0
    for j in range(Rt):
        Z = core.REFERENCES["uniform"](X, rng)
        NZ = core.knn_index(Z, kmax)
        LZ = C.run_grid(Z, NZ, sub, seed=seed)
        kk, KK, ll = [], [], []
        for c, l in zip(idx, LZ):
            if j == 0:   # reproducibility check against the stored singleton protocol
                ks = runner._kprof(NZ, l, scales)
                if not np.allclose(ks, r["ref"]["uniform"]["kap"][0, c], atol=1e-5, equal_nan=True):
                    bad += 1
            if l is None:
                kk.append(np.full(len(scales), np.nan)); KK.append(0); ll.append(np.nan); continue
            l2 = reassign(Z, l)
            kk.append(runner._kprof(NZ, l2, scales)); KK.append(C.n_clusters(l2))
            ll.append(B.log_wss(Z, core.clean_labels(l2)))
        kR.append(kk); KR.append(KK); lwR.append(ll)
    np.savez(out, idx=np.array(idx), kap=np.array(kap), Keff=np.array(Keff), ari=np.array(ari),
             logW=np.array(lw), base=bA, base_keys=np.array(keys), kapR=np.array(kR),
             KeffR=np.array(KR), logWR=np.array(lwR), mismatch=bad)
    return out


def protocol_A(r, z):
    """Copy of res with the density-based candidates replaced by protocol A."""
    q = dict(r); idx = z["idx"]
    for k in ("kap", "kap_all", "Keff", "ari", "logW", "ok"):
        q[k] = np.array(r[k], dtype=float if k not in ("Keff", "ok") else r[k].dtype, copy=True)
    q["kap"][idx] = np.where((z["Keff"] >= 2)[:, None], z["kap"], np.nan)
    q["kap_all"][idx] = z["kap"]
    q["Keff"][idx] = z["Keff"]; q["ok"][idx] = z["Keff"] >= 2
    q["ari"][idx] = z["ari"]; q["logW"][idx] = z["logW"]
    q["base"] = {k: v.copy() for k, v in r["base"].items()}
    for i, k in enumerate(z["base_keys"]):
        q["base"][str(k)][idx] = z["base"][:, i]
    u = r["ref"]["uniform"]
    ku, Ku, lu = u["kap"].astype(float).copy(), u["Keff"].copy(), u["logW"].astype(float).copy()
    ku[:, idx] = z["kapR"]; Ku[:, idx] = z["KeffR"]; lu[:, idx] = z["logWR"]
    q["ref"] = {"uniform": dict(u, kap=ku, Keff=Ku, logW=lu)}
    return q


METHODS = ["NC_combined", "NC_combined_noKtest", "dunn_nn", "cvnn", "dbcv", "wcnn", "silhouette",
           "davies_bouldin", "calinski_harabasz", "dunn", "dsi", "s_dbw", "modularity", "gap_statistic"]


def evaluate_one(p):
    name = os.path.basename(p)[:-4]
    r = A.load(p)
    if r["K_true"] == 1:
        return []
    z = np.load(os.path.join(CACHE, name + ".npz"))
    rows = []
    for prot, q in (("S_singleton", r), ("A_reassigned", protocol_A(r, z))):
        sels = A.method_selections(q)
        oracle = float(np.nanmax(np.where(q["ok"], q["ari"], np.nan)))
        for m in METHODS:
            s = sels.get(m, None)
            if s is None:
                continue
            a = 0.0 if s < 0 else float(q["ari"][s])
            rows.append(dict(dataset=name, protocol=prot, method=m, oracle=oracle, ari=a,
                             regret=oracle - a, K1=s < 0))
    return rows


if __name__ == "__main__":
    from stats import holm, boot_ci
    from scipy.stats import wilcoxon
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    os.makedirs(CACHE, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(ROOT, "results/raw/test/*.pkl")) +
                   glob.glob(os.path.join(ROOT, "results/raw/bench/*.pkl")))
    paths = [p for p in paths if A.load(p)["K_true"] != 1]
    Parallel(n_jobs=nj, verbose=2)(delayed(compute)(p) for p in paths)
    mm = sum(int(np.load(os.path.join(CACHE, os.path.basename(p)[:-4] + ".npz"))["mismatch"]) for p in paths)
    print("reference reproducibility mismatches:", mm)
    df = pd.DataFrame([x for p in paths for x in evaluate_one(p)])
    df["split"] = np.where(df.dataset.str.startswith("syn"), "test", "bench")
    df["unit"] = df.dataset.map(lambda s: "__".join(s.split("__")[:3]) if s.startswith("syn") else s)
    df.to_csv(os.path.join(ROOT, "results/matched_noise_selections.csv"), index=False)
    out = []
    for (split, prot), g in df.groupby(["split", "protocol"]):
        P = g.pivot_table(index="unit", columns="method", values="regret", aggfunc="mean")
        O = g.groupby("unit").oracle.mean().mean()
        rows = []
        for m in METHODS:
            if m == "NC_combined":
                continue
            d = P["NC_combined"] - P[m]
            pv = wilcoxon(d, zero_method="zsplit").pvalue if (d != 0).any() else 1.0
            lo, hi = boot_ci(d)
            rows.append(dict(split=split, protocol=prot, comparator=m, n_units=len(P), oracle_ari=O,
                             regret_rcnna=P["NC_combined"].mean(), regret_comp=P[m].mean(),
                             mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p=pv,
                             K1_rcnna=g[g.method == "NC_combined"].K1.sum()))
        R = pd.DataFrame(rows)
        mk = R.comparator != "NC_combined_noKtest"
        R["p_holm"] = np.nan; R.loc[mk, "p_holm"] = holm(R.loc[mk, "p"].values)
        out.append(R)
    S = pd.concat(out)
    S.to_csv(os.path.join(ROOT, "results/matched_noise_summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S.round(3).to_string())
