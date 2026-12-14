"""Baseline internal validity indices. Each returns a score where HIGHER is
better (lower-is-better indices are negated), except CVNN which needs
candidate-set normalisation and returns its raw (Sep, Com) pair.
Noise (-1) is treated as singleton clusters except in DBCV (native noise)."""
import warnings
import numpy as np
from scipy.spatial.distance import squareform, pdist
from scipy.stats import ks_2samp
from scipy.sparse import csr_matrix
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import genieclust
from .core import clean_labels


def _safe(f):
    def g(*a, **k):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                v = f(*a, **k)
            return float(v) if v is not None and np.isfinite(v) else np.nan
        except Exception:
            return np.nan
    g.__name__ = f.__name__
    return g


@_safe
def silhouette(X, l, D=None):
    return silhouette_score(D, l, metric="precomputed") if D is not None else silhouette_score(X, l)


@_safe
def neg_davies_bouldin(X, l, D=None):
    return -davies_bouldin_score(X, l)


@_safe
def calinski_harabasz(X, l, D=None):
    return calinski_harabasz_score(X, l)


@_safe
def dunn(X, l, D):
    K = l.max() + 1
    diam = max(D[np.ix_(l == a, l == a)].max() for a in range(K))
    if diam == 0:
        return np.nan
    same = l[:, None] == l[None, :]
    return np.where(same, np.inf, D).min() / diam


@_safe
def dunn_nn(X, l, D=None):
    """DuNN (Gagolewski et al. 2022): OWA-based Dunn, M=25 nearest-neighbour
    separation, Min / Max aggregation (their best-performing DuNN_25_Min_Max)."""
    return genieclust.cluster_validity.dunnowa_index(X, l, M=25, owa_numerator="Min",
                                                     owa_denominator="Max")


@_safe
def wcnn(X, l, D=None):
    """WCNN_25 (Gagolewski et al. 2022)."""
    return genieclust.cluster_validity.wcnn_index(X, l, M=25)


def cvnn_parts(X, l, D, N, k=10):
    """CVNN (Liu et al. 2013): returns (Sep, Com); final score needs
    normalisation by the maxima over the candidate set (lower is better)."""
    K = l.max() + 1
    Nk = N[:, :k]
    q = (l[Nk] != l[:, None]).sum(1) / k
    sep = max(q[l == a].mean() for a in range(K))
    com = 0.0
    for a in range(K):
        idx = np.where(l == a)[0]
        if len(idx) > 1:
            sub = D[np.ix_(idx, idx)]
            com += sub.sum() / (len(idx) * (len(idx) - 1))
    return sep, com


@_safe
def dbcv(X, l_raw, D=None):
    from hdbscan.validity import validity_index
    if len(np.unique(l_raw[l_raw >= 0])) < 2:
        return np.nan
    return validity_index(np.asarray(X, np.float64), np.asarray(l_raw, np.int64))


@_safe
def dsi(X, l, D):
    """Distance-based Separability Index (Guan & Loew 2020): mean KS statistic
    between intra-class and between-class distance distributions."""
    K = l.max() + 1
    vals = []
    for a in range(K):
        m = l == a
        if m.sum() < 2 or (~m).sum() < 1:
            continue
        sub = D[np.ix_(m, m)]
        icd = sub[np.triu_indices(m.sum(), 1)]
        bcd = D[np.ix_(m, ~m)].ravel()
        vals.append(ks_2samp(icd, bcd).statistic)
    return np.mean(vals) if vals else np.nan


@_safe
def neg_s_dbw(X, l, D=None):
    """S_Dbw (Halkidi & Vazirgiannis 2001), negated."""
    K = l.max() + 1
    cent = np.array([X[l == a].mean(0) for a in range(K)])
    sig = np.array([X[l == a].var(0) for a in range(K)])
    scat = np.mean(np.linalg.norm(sig, axis=1)) / np.linalg.norm(X.var(0))
    stdev = np.sqrt(np.linalg.norm(sig, axis=1).sum()) / K

    def dens(u, m):
        return (np.linalg.norm(X[m] - u, axis=1) <= stdev).sum()
    tot = 0.0
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            m = (l == a) | (l == b)
            u = (cent[a] + cent[b]) / 2
            den = max(dens(cent[a], m), dens(cent[b], m))
            tot += dens(u, m) / den if den > 0 else 0.0
    return -(scat + tot / (K * (K - 1)))


@_safe
def knn_modularity(X, l, D=None, N=None, k=10):
    """Newman modularity of the partition on the symmetrised kNN graph."""
    n = len(l)
    rows = np.repeat(np.arange(n), k)
    W = csr_matrix((np.ones(n * k), (rows, N[:, :k].ravel())), shape=(n, n))
    W = ((W + W.T) > 0).astype(float).tocoo()
    two_m = W.sum()
    deg = np.bincount(W.row, weights=W.data, minlength=n)
    K = l.max() + 1
    inside = W.data[l[W.row] == l[W.col]].sum()
    dk = np.bincount(l, weights=deg, minlength=K)
    return inside / two_m - ((dk / two_m) ** 2).sum()


def log_wss(X, l):
    """log W_K for the Gap statistic (pooled within-cluster sum of squares)."""
    w = 0.0
    for a in np.unique(l):
        Z = X[l == a]
        w += ((Z - Z.mean(0)) ** 2).sum()
    return np.log(max(w, 1e-300))


def all_baselines(X, l_raw, D, N):
    l = clean_labels(l_raw)
    out = {
        "silhouette": silhouette(X, l, D),
        "davies_bouldin": neg_davies_bouldin(X, l),
        "calinski_harabasz": calinski_harabasz(X, l),
        "dunn": dunn(X, l, D),
        "dunn_nn": dunn_nn(X, l),
        "wcnn": wcnn(X, l),
        "dbcv": dbcv(X, l_raw),
        "dsi": dsi(X, l, D),
        "s_dbw": neg_s_dbw(X, l),
        "modularity": knn_modularity(X, l, N=N),
    }
    out["cvnn_sep"], out["cvnn_com"] = cvnn_parts(X, l, D, N)
    return out
