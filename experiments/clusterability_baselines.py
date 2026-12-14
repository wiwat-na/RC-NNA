"""Revision 3 (B01): clusterability tests compared with the K=1 decision of RC-NNA.

Two published clusterability statistics are added; RC-NNA itself is NOT changed.
  Hopkins : H = sum(u) / (sum(u) + sum(w)), m = 60 (10% of n) probe points;
            u = distance from a point drawn uniformly in the PCA-aligned bounding
            box of the (standardised) data to its nearest data point, w = distance
            from a data point drawn without replacement to its nearest other data
            point (Hopkins & Skellam 1954). Large H indicates clustering.
  Dip-dist: Hartigan's dip statistic of all n(n-1)/2 Euclidean pairwise distances
            (Adolfsson, Ackerman & Brownstein 2019). Large dip indicates multimodality.

Decision schemes, fixed in DESIGN below before any run:
  S1 reference MC : both statistics computed on the observed data and on the SAME
                    R = 50 uniform PCA-box reference sets as RC-NNA (same seeds);
                    p = (1 + #{T_r >= T_0}) / (R + 1); reject if p <= 0.05.
  S2 nominal      : dip p-value of the `diptest` package (treats distances as iid);
                    Hopkins p-value from its Beta(m, m) approximation under a
                    uniform null. Reject if p <= 0.05.
  S3 matched size : thresholds calibrated on INDEPENDENT null sets N(0, I_d),
                    d in {2, 10}, 500 each (new seeds); threshold = empirical 95%
                    quantile of the statistic (Hopkins, dip) or the largest p-value
                    cut-off with null rejection rate <= 5% (RC-NNA, discrete p).
                    Applied to the power cells of the same d (moons/circles: d = 2).
Data: the null families (5 x 500, mode `fitted`) and power cells (36 x 30) of
experiments/calibration.py are regenerated from their stored seeds, so every
method sees identical data and references.

Usage: python experiments/clusterability_baselines.py {stats|matched|verify|summary} [n_jobs]
"""
import os, sys, json, glob
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import beta
import diptest
from joblib import Parallel, delayed
from ncm import core, candidates as C, data as D, analysis as A
import calibration as CAL

OUT = os.environ.get("CB_DIR", os.path.join(ROOT, "results", "raw", "clusterability"))
M_HOP = 60
MATCHED_D = (2, 10)
N_MATCHED = 500
DESIGN = dict(
    statistics=dict(hopkins=f"m={M_HOP}, PCA-aligned bounding box, plain distances, large = clustered",
                    dip_dist="Hartigan dip of all pairwise Euclidean distances (diptest package)"),
    schemes=dict(S1="same R=50 uniform PCA-box references and seeds as RC-NNA, rank p, alpha=0.05",
                 S2="nominal p: diptest table; Hopkins Beta(m,m) upper tail; alpha=0.05",
                 S3="matched size: thresholds from independent N(0,I_d) nulls, d in {2,10}, 500 each, "
                    "seeds 9_000_000 + 1_000*d + rep (references +500_000); RC-NNA run on the same sets"),
    data="calibration.py fitted (5 nulls x 500) and power (36 cells x 30), regenerated from seeds",
    hopkins_seed="default_rng(seed + 900_000) for each data set, reused for its references in order",
    frozen_at="2026-12-13, before any run; RC-NNA unchanged",
    amendment="2026-12-13, after the first null results: Hopkins replaced by Wright (2022) version "
              "(power D, axis-aligned bounding box), seeds + 910_000; first version kept as h0/hR")


def hopkins(X, rng, m=M_HOP):
    mu = X.mean(0); Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T
    U = rng.uniform(Z.min(0), Z.max(0), size=(m, X.shape[1])) @ Vt + mu
    tree = cKDTree(X)
    u = tree.query(U, k=1)[0]
    idx = rng.choice(len(X), m, replace=False)
    w = tree.query(X[idx], k=2)[0][:, 1]
    return float(u.sum() / (u.sum() + w.sum()))


def hopkins_wright(X, rng, m=M_HOP):
    """Amended Hopkins statistic (Wright 2022): distances raised to the power D = number of
    columns, probes uniform in the axis-aligned bounding box of X; Beta(m, m) under CSR."""
    D_ = X.shape[1]
    U = rng.uniform(X.min(0), X.max(0), size=(m, D_))
    tree = cKDTree(X)
    u = tree.query(U, k=1)[0] ** D_
    idx = rng.choice(len(X), m, replace=False)
    w = tree.query(X[idx], k=2)[0][:, 1] ** D_
    return float(u.sum() / (u.sum() + w.sum()))


def one_hopkins2(mode, cell, rep):
    """Amendment (2026-12-13): the pre-specified PCA-box Hopkins statistic gave H ~ 0.80 on
    uniform 2-D data (the PCA box of a square is rotated, so probes fall outside the data);
    it is replaced by the version of Wright (2022). Same data, references and seeds."""
    out = os.path.join(OUT, f"{mode}__{cell}__{rep:04d}.hw.npz")
    if os.path.exists(out):
        return "cached"
    if mode == "matched":
        seed = 9_000_000 + 1_000 * cell + rep
        X = D.preprocess(np.random.default_rng(seed).normal(size=(CAL.N, cell)))
        rr = np.random.default_rng(seed + 500_000)
        refs = [core.ref_uniform_pca(X, rr) for _ in range(CAL.R)]
    else:
        X, refs, seed = _regen(mode, cell, rep)
    hr = np.random.default_rng(seed + 910_000)
    h0 = hopkins_wright(X, hr); hR = np.array([hopkins_wright(Z, hr) for Z in refs])
    np.savez(out, hw0=h0, hwR=hR, hw_p_nominal=float(beta.sf(h0, M_HOP, M_HOP)))
    return "ok"


def dipdist(X):
    return float(diptest.dipstat(pdist(X)))


def stats_for(X, refs, seed):
    hr = np.random.default_rng(seed + 900_000)
    h0, d0 = hopkins(X, hr), dipdist(X)
    hR = np.array([hopkins(Z, hr) for Z in refs]); dR = np.array([dipdist(Z) for Z in refs])
    dp_nom = float(diptest.diptest(pdist(X))[1])
    hp_nom = float(beta.sf(h0, M_HOP, M_HOP))
    return dict(h0=h0, d0=d0, hR=hR, dR=dR, dip_p_nominal=dp_nom, hop_p_nominal=hp_nom)


def _regen(mode, cell, rep):
    seed = 7_000_000 + 10_000 * ["fitted", "known", "power"].index(mode) + 1_000 * cell + rep
    rng = np.random.default_rng(seed)
    X = CAL.gen_alt(CAL.POWER_GRID[cell], rng)[0] if mode == "power" else CAL.gen_null(CAL.NULLS[cell], rng)
    X = D.preprocess(X)
    rr = np.random.default_rng(seed + 500_000)
    refs = [core.ref_uniform_pca(X, rr) for _ in range(CAL.R)]
    return X, refs, seed


def one_stats(mode, cell, rep):
    out = os.path.join(OUT, f"{mode}__{cell}__{rep:04d}.npz")
    if os.path.exists(out):
        return "cached"
    X, refs, seed = _regen(mode, cell, rep)
    s = stats_for(X, refs, seed)
    np.savez(out + ".tmp.npz", **s); os.replace(out + ".tmp.npz", out)
    return "ok"


def _profile(Z, specs, seed):
    NZ = core.knn_index(Z, max(CAL.SCALES))
    L = C.run_grid(Z, NZ, specs, seed=seed)
    kap, kc, nn = [], [], []
    for l in L:
        if l is None:
            kap.append(np.full(len(CAL.SCALES), np.nan)); kc.append(0); nn.append(0); continue
        lc = core.clean_labels(l); kc.append(int(lc.max()) + 1); nn.append(C.n_clusters(l))
        kap.append(np.zeros(len(CAL.SCALES)) if lc.max() == 0 else core.kappa_profile(NZ, lc, CAL.SCALES))
    return np.array(kap), np.array(kc), np.array(nn)


def rcnna_decision(X, refs, seed):
    """Frozen RC-NNA decision (uniform reference, R = 50) computed in one pass."""
    specs = C.make_grid(X, core.knn_index(X, max(CAL.SCALES)))
    k0, kc0, nn0 = _profile(X, specs, seed)
    ok = nn0 >= 2
    kR, nR = [], []
    for Z in refs:
        k, _, nn = _profile(Z, specs, seed); kR.append(k); nR.append(nn)
    res = dict(kap=k0, kap_all=k0, kclean=kc0, ok=ok, Keff=np.where(ok, 2, 1), n=len(X), scales=CAL.SCALES,
               ref={"uniform": dict(kap=np.array(kR), Keff=np.array(nR))})
    sel, p, _, T0 = A.select_nc(res, "uniform", return_parts=True)
    return sel >= 0, float(p), float(T0)


def one_matched(d, rep):
    out = os.path.join(OUT, f"matched__{d}__{rep:04d}.npz")
    if os.path.exists(out):
        return "cached"
    seed = 9_000_000 + 1_000 * d + rep
    X = D.preprocess(np.random.default_rng(seed).normal(size=(CAL.N, d)))
    rr = np.random.default_rng(seed + 500_000)
    refs = [core.ref_uniform_pca(X, rr) for _ in range(CAL.R)]
    s = stats_for(X, refs, seed)
    rej, p, T0 = rcnna_decision(X, refs, seed)
    np.savez(out + ".tmp.npz", rc_reject=rej, rc_p=p, rc_T0=T0, **s); os.replace(out + ".tmp.npz", out)
    return "ok"


def verify(n=6):
    """The one-pass RC-NNA decision on regenerated data must reproduce the stored decisions."""
    cal = pd.read_csv(os.path.join(ROOT, "results", "calibration_decisions.csv"))
    rows = cal[cal["mode"].isin(["fitted", "power"])].sample(n, random_state=1)
    out = []
    for _, r in rows.iterrows():
        X, refs, seed = _regen(r["mode"], int(r.cell), int(r.rep))
        rej, p, T0 = rcnna_decision(X, refs, seed)
        out.append(dict(mode=r["mode"], cell=r.cell, rep=r.rep, p_stored=r.p, p_new=p, T0_stored=r.T0, T0_new=T0,
                        same=bool(np.isclose(p, r.p) and (np.isclose(T0, r.T0, atol=1e-6) or (np.isinf(T0) and np.isinf(r.T0))))))
    df = pd.DataFrame(out); print(df.to_string()); return df


def mcp(t0, tR):
    return (1 + np.sum(tR >= t0)) / (len(tR) + 1)


def summary():
    cal = pd.read_csv(os.path.join(ROOT, "results", "calibration_decisions.csv"))
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "*__*.npz"))):
        if ".tmp" in f or f.endswith(".hw.npz"):
            continue
        mode, cell, rep = os.path.basename(f)[:-4].split("__")
        z = np.load(f)
        r = dict(mode=mode, cell=int(cell), rep=int(rep), h0=float(z["h0"]), d0=float(z["d0"]),
                 hop_p_mc=mcp(z["h0"], z["hR"]), dip_p_mc=mcp(z["d0"], z["dR"]),
                 hop_p_nom=float(z["hop_p_nominal"]), dip_p_nom=float(z["dip_p_nominal"]))
        fh = f[:-4] + ".hw.npz"
        if os.path.exists(fh):
            zh = np.load(fh)
            r.update(hw0=float(zh["hw0"]), hw_p_mc=mcp(zh["hw0"], zh["hwR"]), hw_p_nom=float(zh["hw_p_nominal"]))
        if mode == "matched":
            r.update(rc_p=float(z["rc_p"]), rc_reject=bool(z["rc_reject"]), rc_T0=float(z["rc_T0"]))
        rows.append(r)
    S = pd.DataFrame(rows)
    c = cal[cal["mode"].isin(["fitted", "power"])][["mode", "cell", "rep", "p", "reject", "T0"]]
    c = c.rename(columns={"p": "rc_p", "reject": "rc_reject", "T0": "rc_T0"})
    S = pd.concat([S[S["mode"] == "matched"],
                   S[S["mode"] != "matched"].drop(columns=[x for x in ("rc_p", "rc_reject", "rc_T0") if x in S]).merge(c, on=["mode", "cell", "rep"], how="left")])
    S.to_csv(os.path.join(ROOT, "results", "clusterability_rows.csv"), index=False)
    return S


if __name__ == "__main__":
    what = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    os.makedirs(OUT, exist_ok=True)
    dp = os.path.join(ROOT, "results", "clusterability_design.json")
    if not os.path.exists(dp):
        json.dump(DESIGN, open(dp, "w"), indent=1)
    if what == "verify":
        verify()
    elif what == "stats":
        jobs = [("fitted", c, r) for r in range(CAL.N_FITTED) for c in range(len(CAL.NULLS))] + \
               [("power", c, r) for r in range(CAL.N_POWER) for c in range(len(CAL.POWER_GRID))]
        res = Parallel(n_jobs=nj, verbose=2)(delayed(one_stats)(*j) for j in jobs)
        print({k: res.count(k) for k in set(res)})
    elif what == "matched":
        jobs = [(d, r) for r in range(N_MATCHED) for d in MATCHED_D]
        res = Parallel(n_jobs=nj, verbose=2)(delayed(one_matched)(*j) for j in jobs)
        print({k: res.count(k) for k in set(res)})
    elif what == "hopkins2":
        jobs = [("fitted", c, r) for r in range(CAL.N_FITTED) for c in range(len(CAL.NULLS))] + \
               [("power", c, r) for r in range(CAL.N_POWER) for c in range(len(CAL.POWER_GRID))] + \
               [("matched", d, r) for r in range(N_MATCHED) for d in MATCHED_D]
        res = Parallel(n_jobs=nj, verbose=2)(delayed(one_hopkins2)(*j) for j in jobs)
        print({k: res.count(k) for k in set(res)})
    elif what == "summary":
        print(summary().groupby("mode").size())
