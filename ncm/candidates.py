"""Candidate partition grid. Hyper-parameters are fixed from the data X once
(never from ground truth) and re-used unchanged on every reference set."""
import warnings
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN
from sklearn.mixture import GaussianMixture
import genieclust

KRANGE = tuple(range(2, 16))
ALGOS = ("kmeans", "ward", "average", "spectral", "gmm", "genie", "dbscan", "hdbscan")


def make_grid(X, Nmax, krange=KRANGE, algos=ALGOS):
    """Return list of candidate specs (dicts). DBSCAN eps from quantiles of
    the 5-NN distance of X (label-free)."""
    specs = []
    for a in algos:
        if a in ("dbscan", "hdbscan"):
            continue
        for K in krange:
            if K < len(X):
                specs.append({"algo": a, "K": K})
    if "dbscan" in algos:
        d5 = np.linalg.norm(X - X[Nmax[:, 4]], axis=1)
        for q in (0.5, 0.75, 0.9, 0.97):
            specs.append({"algo": "dbscan", "eps": float(np.quantile(d5, q)), "q": q})
    if "hdbscan" in algos:
        for mcs in (5, 10, 20, 40):
            specs.append({"algo": "hdbscan", "mcs": mcs})
    return specs


def _spectral_embedding(X, Nmax, kmax):
    n = len(X)
    k = min(10, Nmax.shape[1])
    rows = np.repeat(np.arange(n), k)
    W = csr_matrix((np.ones(n * k), (rows, Nmax[:, :k].ravel())), shape=(n, n))
    W = ((W + W.T) > 0).astype(float)
    d = np.asarray(W.sum(1)).ravel()
    Dm = diags(1 / np.sqrt(np.maximum(d, 1e-12)))
    M = Dm @ W @ Dm
    m = min(kmax, n - 2)
    vals, vecs = eigsh(M, k=m, which="LA", v0=np.ones(n) / np.sqrt(n))
    o = np.argsort(-vals)
    return vecs[:, o] * (1 / np.sqrt(np.maximum(d, 1e-12)))[:, None]


def run_grid(X, Nmax, specs, seed=0):
    """Run all specs on X. Returns list of label arrays (or None on failure)."""
    out = [None] * len(specs)
    Ks = [s.get("K") for s in specs]
    need = {s["algo"] for s in specs}
    cache = {}
    if "dbscan" in need:
        # label-free rule re-applied on THIS dataset (reference sets included):
        # eps = q-quantile of the 5-NN distance. Using X's absolute eps on a
        # reference set of different density biased Gamma (Gate B finding).
        cache["d5"] = np.linalg.norm(X - X[Nmax[:, 4]], axis=1)
    if "ward" in need:
        cache["ward"] = linkage(X, "ward")
    if "average" in need:
        cache["average"] = linkage(X, "average")
    if "spectral" in need:
        kmax = max(s["K"] for s in specs if s["algo"] == "spectral")
        try:
            cache["spectral"] = _spectral_embedding(X, Nmax, kmax)
        except Exception:
            cache["spectral"] = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, s in enumerate(specs):
            a = s["algo"]
            try:
                if a == "kmeans":
                    l = KMeans(s["K"], n_init=3, random_state=seed).fit_predict(X)
                elif a in ("ward", "average"):
                    l = fcluster(cache[a], s["K"], "maxclust") - 1
                elif a == "spectral":
                    E = cache["spectral"]
                    if E is None:
                        continue
                    V = E[:, :s["K"]]
                    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
                    l = KMeans(s["K"], n_init=3, random_state=seed).fit_predict(V)
                elif a == "gmm":
                    l = GaussianMixture(s["K"], covariance_type="full", n_init=1,
                                        reg_covar=1e-4, random_state=seed).fit_predict(X)
                elif a == "genie":
                    l = genieclust.Genie(n_clusters=s["K"], gini_threshold=0.3,
                                         verbose=False).fit_predict(X)
                elif a == "dbscan":
                    l = DBSCAN(eps=float(np.quantile(cache["d5"], s["q"])), min_samples=5).fit_predict(X)
                elif a == "hdbscan":
                    l = HDBSCAN(min_cluster_size=s["mcs"]).fit_predict(X)
                out[i] = np.asarray(l)
            except Exception:
                out[i] = None
    return out


def n_clusters(l):
    """Number of non-noise clusters."""
    return len(np.unique(l[l >= 0]))


def random_partitions(X, K, B, rng):
    """Akhanli & Hennig (2020)-style random clusterings: 'stupid K-centroids'
    (random centres, nearest-centre assignment) and 'stupid nearest
    neighbours' (random seeds grown by nearest-neighbour chaining)."""
    n = len(X)
    out = []
    for b in range(B):
        c = rng.choice(n, K, replace=False)
        D = ((X[:, None, :] - X[c][None]) ** 2).sum(-1)
        out.append(D.argmin(1))
        # stupid nearest neighbours: grow clusters by repeatedly assigning the
        # unassigned point closest to any assigned point
        c = rng.choice(n, K, replace=False)
        lab = -np.ones(n, int)
        lab[c] = np.arange(K)
        dmin = ((X[:, None, :] - X[c][None]) ** 2).sum(-1)
        best = dmin.argmin(1)
        bd = dmin.min(1)
        bl = best.copy()
        bd[c] = np.inf
        for _ in range(n - K):
            j = int(np.argmin(bd))
            lab[j] = bl[j]
            bd[j] = np.inf
            dj = ((X - X[j]) ** 2).sum(1)
            upd = (dj < bd) & (lab < 0)
            bd[upd] = dj[upd]
            bl[upd] = lab[j]
        out.append(lab)
    return out
