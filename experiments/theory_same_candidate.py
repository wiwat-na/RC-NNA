"""Revision 3 (A01): Theorem 5 / Assumption (A2) with the SAME candidate
procedure on the data and on the references (secondary, numerical only).

Data: two noiseless half-circles ("moons", arc parameter uniform), n points,
standardised; reference: uniform in the principal-component box of the data
(the frozen primary reference), R = 10 per data set; scale k = 10.
Candidates: k-means, Ward, average linkage, spectral (k = 10 graph), Genie,
each with K in {2, 4, 6, 8} (the frozen hyper-parameter rules).
For every data set and candidate we record whether the data partition meets
the setting of Theorem 5: (a) no edge of G_k joins the two curves, (b) every
cluster lies on one curve and is a contiguous arc (for K = 2: equals the curve
partition C*).  For each algorithm whose K = 2 partition equals C*, and each
K > 2 partition of the same algorithm that is a contiguous refinement, we
compute Delta_ref = xbar_ref(C_K) - xbar_ref(C*) with the same algorithm on the
references (normalised cuts b = x/q, convention b = 1 if fewer than two
clusters), the data term x/q, and the gap difference.
Writes results/theory_same_candidate.csv (one row per data set x algorithm x K)."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from ncm import core, candidates as C, data as D

K_ARCS = (2, 4, 6, 8)
ALGOS = ("kmeans", "ward", "average", "spectral", "genie")
NS = (600, 1200, 2400, 4800)
REPS, R, k = 10, 10, 10


def moons(n, rng):
    t = np.sort(rng.uniform(0, np.pi, n // 2)), np.sort(rng.uniform(0, np.pi, n - n // 2))
    X = np.r_[np.c_[np.cos(t[0]), np.sin(t[0])], np.c_[1 - np.cos(t[1]), 0.5 - np.sin(t[1])]]
    curve = np.r_[np.zeros(n // 2, int), np.ones(n - n // 2, int)]
    return X, curve  # points of each curve are ordered by arc parameter


def bcut(N, l):
    """normalised cut b = x/q at scale k (b = 1 for fewer than two clusters)."""
    lc = core.clean_labels(l)
    if lc.max() == 0:
        return 1.0
    n = len(lc); _, cnt = np.unique(lc, return_counts=True)
    q = 1 - (cnt * (cnt - 1)).sum() / (n * (n - 1))
    x = np.mean(lc[N[:, :k]] != lc[:, None])
    return x / q


def contiguous_refinement(l, curve):
    for c in np.unique(l):
        if len(np.unique(curve[l == c])) > 1:
            return False
    for cv in (0, 1):
        seq = l[curve == cv]
        runs = 1 + np.count_nonzero(seq[1:] != seq[:-1])
        if runs != len(np.unique(seq)):
            return False
    return True


def one(n, rep):
    rng = np.random.default_rng(31_000_000 + 1000 * n + rep)
    X, curve = moons(n, rng)
    X = D.preprocess(X)
    N = core.knn_index(X, k)
    cross = int(np.sum(curve[N] != curve[:, None]))
    specs = [{"algo": a, "K": K} for a in ALGOS for K in K_ARCS]
    L = C.run_grid(X, N, specs, seed=rep)
    rr = np.random.default_rng(31_500_000 + 1000 * n + rep)
    BR = []
    for _ in range(R):
        Z = core.ref_uniform_pca(X, rr); NZ = core.knn_index(Z, k)
        BR.append([bcut(NZ, l) if l is not None else np.nan for l in C.run_grid(Z, NZ, specs, seed=rep)])
    BR = np.nanmean(np.array(BR), 0)
    rows = []
    for a in ALGOS:
        i2 = specs.index({"algo": a, "K": 2})
        l2 = L[i2]
        star = l2 is not None and contiguous_refinement(l2, curve) and len(np.unique(l2)) == 2
        for K in K_ARCS:
            i = specs.index({"algo": a, "K": K}); l = L[i]
            ok = l is not None and contiguous_refinement(l, curve)
            row = dict(n=n, rep=rep, algo=a, K=K, cross_edges=cross, star_ok=star, refinement=ok,
                       data_term=bcut(N, l) if l is not None else np.nan, ref_term=BR[i])
            if star and K > 2:
                row["delta_ref"] = BR[i] - BR[i2]
                row["gap_diff"] = (BR[i] - row["data_term"]) - (BR[i2] - bcut(N, l2))
            rows.append(row)
    return rows


if __name__ == "__main__":
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    out = Parallel(n_jobs=nj, verbose=5)(delayed(one)(n, r) for n in NS for r in range(REPS))
    df = pd.DataFrame([x for o in out for x in o])
    df.to_csv(os.path.join(ROOT, "results", "theory_same_candidate.csv"), index=False)
    pd.set_option("display.width", 200)
    print("cross-curve edges:", df.groupby("n").cross_edges.max().to_dict())
    print(df.groupby(["algo", "n"]).agg(star=("star_ok", "mean")).unstack())
    v = df[df.star_ok & (df.K > 2)]
    print(v.groupby(["algo", "K", "n"]).agg(refin=("refinement", "mean")).unstack())
    w = v[v.refinement].copy(); w["scaled"] = w.delta_ref / np.sqrt(k / w.n)
    print(w.groupby(["algo", "K", "n"]).agg(m=("scaled", "mean"), s=("scaled", "std"), cnt=("scaled", "size"),
                                           pos=("delta_ref", lambda x: (x > 0).mean()),
                                           gap_pos=("gap_diff", lambda x: (x > 0).mean())).round(3))
