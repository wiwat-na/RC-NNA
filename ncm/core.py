"""Core index: kappa_s (exact chance correction), exact permutation moments,
reference-data gap Gamma, combined selection rule, Monte Carlo test, pairwise
decomposition (N6) and edge-AMI alternative.

Conventions
-----------
* Directed kNN graph, out-degree k, no self loops, Euclidean metric.
  Ties are broken by point index (stable sort), independent of labels.
* Labels: integer array; noise (-1) is converted to singleton clusters.
"""
import numpy as np
from scipy.spatial import cKDTree

SCALES = (5, 10, 20, 40)


# ---------------------------------------------------------------- graph
def knn_index(X, kmax):
    """Return (n, kmax) neighbour index matrix, self excluded, ties by index."""
    X = np.asarray(X, float)
    n = len(X)
    kmax = min(kmax, n - 1)
    tree = cKDTree(X)
    # ask for a few extra to survive duplicates / self not being first
    kk = min(n, kmax + 1)
    d, idx = tree.query(X, k=kk)
    out = np.empty((n, kmax), dtype=np.int64)
    for i in range(n):
        di, ii = d[i], idx[i]
        m = ii != i
        di, ii = di[m], ii[m]
        o = np.lexsort((ii, di))  # distance, then index
        ii = ii[o][:kmax]
        if len(ii) < kmax:  # extremely rare (duplicates with self beyond kk)
            rest = np.argsort(np.linalg.norm(X - X[i], axis=1), kind="stable")
            rest = rest[rest != i][:kmax]
            ii = rest
        out[i] = ii
    return out


def scales_for(n, scales=SCALES):
    return tuple(s for s in scales if s < n)


def clean_labels(labels):
    """Map labels to 0..K-1; noise (-1) -> singleton clusters."""
    l = np.asarray(labels).copy()
    if (l < 0).any():
        nxt = l.max() + 1
        neg = np.where(l < 0)[0]
        l[neg] = nxt + np.arange(len(neg))
    _, l = np.unique(l, return_inverse=True)
    return l


# ---------------------------------------------------------------- moments
def _falling(x, r):
    out = np.ones_like(x, dtype=float)
    for j in range(r):
        out = out * (x - j)
    return out


def label_probs(sizes, n):
    """p2, p3, p4: probability that 2 / 3 distinct points share a label, and
    that two disjoint pairs are each label-homogeneous, under a uniformly
    random size-preserving permutation of labels."""
    s = np.asarray(sizes, float)
    p2 = _falling(s, 2).sum() / (n * (n - 1))
    p3 = _falling(s, 3).sum() / (n * (n - 1) * (n - 2)) if n >= 3 else 0.0
    if n >= 4:
        f2 = _falling(s, 2)
        p4 = (_falling(s, 4).sum() + f2.sum() ** 2 - (f2 ** 2).sum()) / (
            n * (n - 1) * (n - 2) * (n - 3))
    else:
        p4 = 0.0
    return p2, p3, p4


def graph_counts(N):
    """Edge-pair counts of a directed graph given by neighbour matrix N.
    m: edges; r: ordered pairs (e, reverse(e)); T3: ordered pairs sharing
    exactly one vertex; T4: ordered pairs with 4 distinct vertices."""
    n, k = N.shape
    m = n * k
    src = np.repeat(np.arange(n), k)
    dst = N.ravel()
    key = src * n + dst
    rkey = dst * n + src
    r = np.isin(rkey, key).sum()          # each mutual edge counted once per direction
    deg = np.bincount(src, minlength=n) + np.bincount(dst, minlength=n)
    T3 = (deg.astype(float) ** 2).sum() - 2 * m - 2 * r
    T4 = float(m) * m - m - r - T3
    return m, r, T3, T4


def exact_moments(N, labels):
    """Exact E0[A] and Var0[A] under size-preserving label permutation (N3)."""
    l = clean_labels(labels)
    n = len(l)
    sizes = np.bincount(l)
    p2, p3, p4 = label_probs(sizes, n)
    m, r, T3, T4 = graph_counts(N)
    ES2 = (m + r) * p2 + T3 * p3 + T4 * p4
    var = (ES2 - (m * p2) ** 2) / m ** 2
    return p2, max(var, 0.0)


# ---------------------------------------------------------------- kappa
def agreement(N, l):
    return float((l[N] == l[:, None]).mean())


def kappa_s(N, labels):
    """Chance-corrected kNN agreement at one scale. Returns (kappa, A, E0)."""
    l = clean_labels(labels)
    n = len(l)
    sizes = np.bincount(l)
    E0 = (sizes * (sizes - 1)).sum() / (n * (n - 1))
    A = agreement(N, l)
    if E0 >= 1:  # K = 1: undefined
        return np.nan, A, E0
    return (A - E0) / (1 - E0), A, E0


def kappa_profile(Nmax, labels, scales):
    """kappa_s for each scale (Nmax[:, :s])."""
    return np.array([kappa_s(Nmax[:, :s], labels)[0] for s in scales])


def z_score(N, labels):
    k, A, E0 = kappa_s(N, labels)
    _, v = exact_moments(N, labels)
    return (A - E0) / np.sqrt(v) if v > 0 else np.nan


def pairwise_decomposition(N, labels):
    """N6. kappa = 1 - sum_{a<b} w_ab * rho_ab where
    rho_ab = observed cross fraction between a,b / chance cross fraction,
    w_ab = chance fraction share. Returns (rho, w) as KxK symmetric matrices."""
    l = clean_labels(labels)
    n = len(l)
    K = l.max() + 1
    sizes = np.bincount(l, minlength=K).astype(float)
    C = np.zeros((K, K))
    np.add.at(C, (np.repeat(l, N.shape[1]), l[N.ravel()]), 1)
    obs = (C + C.T) / C.sum()                     # symmetric observed fraction (a!=b)
    chance = 2 * np.outer(sizes, sizes) / (n * (n - 1))
    np.fill_diagonal(obs, 0)
    np.fill_diagonal(chance, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(chance > 0, obs / chance, 0.0)
    w = chance / np.triu(chance, 1).sum()
    return rho, w


# ---------------------------------------------------------------- edge-AMI
def _edge_mi(l, N, K):
    C = np.zeros((K, K))
    np.add.at(C, (np.repeat(l, N.shape[1]), l[N.ravel()]), 1)
    P = C / C.sum()
    pr, pc = P.sum(1), P.sum(0)
    nz = P > 0
    mi = (P[nz] * np.log(P[nz] / np.outer(pr, pc)[nz])).sum()
    h = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    return mi, max(h(pr), h(pc))


def edge_ami(N, labels, B=30, rng=None):
    """Edge AMI; E0[I] by Monte Carlo permutation (no closed form used)."""
    rng = np.random.default_rng(rng)
    l = clean_labels(labels)
    K = l.max() + 1
    if K < 2:
        return np.nan
    mi, hmax = _edge_mi(l, N, K)
    e = np.mean([_edge_mi(rng.permutation(l), N, K)[0] for _ in range(B)])
    return (mi - e) / (hmax - e) if hmax > e else np.nan


# ---------------------------------------------------------------- references
def ref_uniform_pca(X, rng):
    """Uniform in the PCA-aligned bounding box (Tibshirani et al. 2001)."""
    mu = X.mean(0)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T
    return rng.uniform(Z.min(0), Z.max(0), size=Z.shape) @ Vt + mu


def ref_gaussian(X, rng):
    return rng.multivariate_normal(X.mean(0), np.cov(X.T), size=len(X),
                                   method="svd")


REFERENCES = {"uniform": ref_uniform_pca, "gaussian": ref_gaussian}


# ---------------------------------------------------------------- selection
def combined_rule(kbar, gamma, tau=0.9):
    """Return index of selected candidate (N5): among candidates with
    kbar >= tau * max(kbar), the one with the largest gamma."""
    kbar = np.asarray(kbar, float)
    gamma = np.asarray(gamma, float)
    ok = np.isfinite(kbar) & np.isfinite(gamma)
    if not ok.any():
        return -1                      # no valid candidate -> caller reports K=1
    mk = np.max(kbar[ok])
    # tau*mk for mk > 0 (frozen rule); written as mk - (1-tau)|mk| so that the
    # maximiser is always eligible, also when mk <= 0 (revision R12)
    elig = ok & (kbar >= mk - (1 - tau) * abs(mk))
    g = np.where(elig, gamma, -np.inf)
    return int(np.argmax(g))           # ties -> lowest candidate index
