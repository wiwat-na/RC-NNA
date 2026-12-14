"""Numerical check of Theorem 7 (dimension-mismatch split bias).
(a) Lemma 7.1: on a noiseless half-circle, every contiguous cut is crossed by
    at most k(k+1) directed kNN edges.
(b) Gap of contiguous K-arc partitions of noiseless two moons ~= reference
    term x_ref/q_ref; the data term is O(K k / n) while the reference term is
    of order (k/n)^(1/2) and grows with K."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sklearn.cluster import KMeans
from ncm import core
rng = np.random.default_rng(0)
out = {"lemma": [], "gap": []}


def moons(n, rng):
    m = n // 2
    t1 = np.sort(rng.uniform(0, np.pi, m)); t2 = np.sort(rng.uniform(0, np.pi, n - m))
    A = np.c_[np.cos(t1), np.sin(t1)]; B = np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]
    return np.r_[A, B], np.r_[t1, t2 + 10], np.r_[np.zeros(m, int), np.ones(n - m, int)]


# (a) lemma on a single half circle, random cut points, several n and k
for n in (300, 1200, 4800):
    t = np.sort(rng.uniform(0, np.pi, n)); X = np.c_[np.cos(t), np.sin(t)]
    for k in (5, 10, 20, 40):
        N = core.knn_index(X, k)
        worst = 0
        for c in rng.integers(1, n - 1, 200):
            lab = (np.arange(n) >= c).astype(int)
            worst = max(worst, int((lab[N] != lab[:, None]).sum()))
        out["lemma"].append(dict(n=n, k=k, max_cross_edges=worst, bound=k * (k + 1)))
        print("lemma", n, k, worst, "<=", k * (k + 1))

# (b) gap decomposition on noiseless moons
for n in (600, 2400, 9600):
    X, t, y = moons(n, rng)
    X = (X - X.mean(0)) / X.std(0)
    k = 10
    N = core.knn_index(X, k)
    refs = [core.ref_uniform_pca(X, np.random.default_rng(r)) for r in range(10)]
    for K in (2, 4, 6, 8):
        # contiguous arcs: split each moon into K/2 equal-count arcs
        lab = np.zeros(n, int)
        for c in (0, 1):
            idx = np.where(y == c)[0]; idx = idx[np.argsort(t[idx])]
            for j, part in enumerate(np.array_split(idx, K // 2)):
                lab[part] = c * (K // 2) + j
        kd, A, E0 = core.kappa_s(N, lab)
        x_data = 1 - A
        xr, qr = [], []
        for Z in refs:
            lz = KMeans(K, n_init=3, random_state=0).fit_predict(Z)
            NZ = core.knn_index(Z, k)
            _, Az, Ez = core.kappa_s(NZ, lz); xr.append(1 - Az); qr.append(1 - Ez)
        ref_term = float(np.mean(np.array(xr) / np.array(qr)))
        data_term = x_data / (1 - E0)
        bound = (K - 2) * (k + 1) / (n * (1 - E0))
        out["gap"].append(dict(n=n, K=K, gap=ref_term - data_term, ref_term=ref_term,
                               data_term=data_term, data_bound=bound))
        print("gap", n, K, f"gap={ref_term - data_term:.4f} ref={ref_term:.4f} data={data_term:.5f} bound={bound:.5f}")
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "theory_moons_check.json"), "w"), indent=1)
