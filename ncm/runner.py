"""Compute and cache everything needed for offline evaluation of one dataset."""
import os, pickle, time
import numpy as np
from scipy.spatial.distance import squareform, pdist
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from . import core, candidates as C, baselines as B

S_EXT = (5, 10, 20, 40, 80, 160)


def twonn_dim(X, N):
    """Intrinsic dimension at the neighbourhood scale used by the index:
    m = log 2 / median log(r_2k / r_k) with k = 20 (k = N.shape[1]//2 if
    smaller). Small-scale estimators such as TwoNN see the noise dimension;
    this one measures the scale of the kNN graph (k = 20..40)."""
    k = min(20, N.shape[1] // 2)
    rk = np.linalg.norm(X - X[N[:, k - 1]], axis=1)
    r2k = np.linalg.norm(X - X[N[:, 2 * k - 1]], axis=1)
    m = (rk > 0) & (r2k > rk)
    return float(np.log(2) / np.median(np.log(r2k[m] / rk[m]))) if m.any() else X.shape[1]


def ref_idmatch(X, rng, m):
    """Uniform in the box spanned by the top-m principal components (others 0)."""
    mu = X.mean(0)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T
    U = np.zeros_like(Z)
    U[:, :m] = rng.uniform(Z[:, :m].min(0), Z[:, :m].max(0), size=(len(X), m))
    return U @ Vt + mu


def _kprof(Nmax, l, scales):
    if l is None:
        return np.full(len(scales), np.nan)
    lc = core.clean_labels(l)
    if lc.max() == 0:
        return np.zeros(len(scales))  # K = 1 convention: no agreement beyond chance
    return core.kappa_profile(Nmax, lc, scales)


def run_dataset(X, y, out_path, refs=("uniform", "gaussian"), R=10, seed=0,
                with_baselines=True, with_ah=True, B_ah=10):
    t0 = time.time()
    n, d = X.shape
    scales = core.scales_for(n, S_EXT)
    kmax = max(scales)
    N = core.knn_index(X, kmax)
    specs = C.make_grid(X, N)
    L = C.run_grid(X, N, specs, seed=seed)
    ok = np.array([l is not None and C.n_clusters(l) >= 2 for l in L])
    res = dict(n=n, d=d, K_true=int(len(np.unique(y))), specs=specs, scales=scales,
               ok=ok, Keff=np.array([C.n_clusters(l) if l is not None else 0 for l in L]))
    res["kap"] = np.array([_kprof(N, l, scales) if o else np.full(len(scales), np.nan)
                           for l, o in zip(L, ok)])
    def _e0(l):
        sz = np.bincount(core.clean_labels(l)); return (sz * (sz - 1)).sum() / (n * (n - 1))
    res["E0"] = np.array([_e0(l) if o else np.nan for l, o in zip(L, ok)])
    res["ari"] = np.array([adjusted_rand_score(y, l) if o else np.nan for l, o in zip(L, ok)])
    res["ami"] = np.array([adjusted_mutual_info_score(y, l) if o else np.nan for l, o in zip(L, ok)])
    res["z10"] = np.array([core.z_score(N[:, :10], l) if o else np.nan for l, o in zip(L, ok)])
    res["eami"] = np.array([core.edge_ami(N[:, :10], l, B=20, rng=seed) if o else np.nan
                            for l, o in zip(L, ok)])
    res["logW"] = np.array([B.log_wss(X, core.clean_labels(l)) if o else np.nan for l, o in zip(L, ok)])
    res["logW1"] = B.log_wss(X, np.zeros(n, int))
    res["idim"] = float(twonn_dim(X, N))
    t1 = time.time()
    if with_baselines:
        D = squareform(pdist(X))
        bl = [B.all_baselines(X, l, D, N) if o else None for l, o in zip(L, ok)]
        keys = [k for k in bl[np.argmax(ok)].keys()] if ok.any() else []
        res["base"] = {k: np.array([b[k] if b else np.nan for b in bl]) for k in keys}
    t2 = time.time()
    res["ref"] = {}
    for t in refs:
        rng = np.random.default_rng(1000 + seed)
        kR, KR, lwR, lw1R = [], [], [], []
        Rt = R[t] if isinstance(R, dict) else R
        for r in range(Rt):
            if t == "idmatch":
                m = int(np.clip(round(res["idim"]), 1, d))
                Z = ref_idmatch(X, rng, m)
            else:
                Z = core.REFERENCES[t](X, rng)
            NZ = core.knn_index(Z, kmax)
            LZ = C.run_grid(Z, NZ, specs, seed=seed)
            kR.append([_kprof(NZ, l, scales) for l in LZ])
            KR.append([C.n_clusters(l) if l is not None else 0 for l in LZ])
            lwR.append([B.log_wss(Z, core.clean_labels(l)) if l is not None else np.nan for l in LZ])
            lw1R.append(B.log_wss(Z, np.zeros(n, int)))
        res["ref"][t] = dict(kap=np.array(kR), Keff=np.array(KR), logW=np.array(lwR),
                             logW1=np.array(lw1R))
    t3 = time.time()
    if with_ah:
        rng = np.random.default_rng(2000 + seed)
        ah = {}
        for K in C.KRANGE:
            if K >= n:
                continue
            P = C.random_partitions(X, K, B_ah, rng)
            ah[K] = np.array([_kprof(N, p, scales) for p in P])
        res["ah"] = ah
    res["time"] = dict(index=t1 - t0, baselines=t2 - t1, refs=t3 - t2, ah=time.time() - t3,
                       per_ref=(t3 - t2) / max(1, sum(R.values()) if isinstance(R, dict) else R * len(refs)))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path + ".tmp", "wb") as f:
        pickle.dump(res, f)
    os.replace(out_path + ".tmp", out_path)
    return res
