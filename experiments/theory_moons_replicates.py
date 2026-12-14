"""Revision R10: replicate the numerical illustration of Theorem 5 (Figure 1)
with 20 independent noiseless two-moons samples per n (10 uniform reference
sets each, k-means on the reference, k = 10). Reports mean and SD."""
import sys, os, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sklearn.cluster import KMeans
from ncm import core


def moons(n, rng):
    m = n // 2
    t1 = np.sort(rng.uniform(0, np.pi, m)); t2 = np.sort(rng.uniform(0, np.pi, n - m))
    A = np.c_[np.cos(t1), np.sin(t1)]; B = np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]
    return np.r_[A, B], np.r_[t1, t2 + 10], np.r_[np.zeros(m, int), np.ones(n - m, int)]


k, REPS, NREF = 10, 20, 10
rows = []
for n in (600, 2400, 9600):
    for rep in range(REPS):
        rng = np.random.default_rng(90_000 + 100 * rep + n)
        X, t, y = moons(n, rng)
        X = (X - X.mean(0)) / X.std(0)
        N = core.knn_index(X, k)
        refs = [core.ref_uniform_pca(X, np.random.default_rng(10_000 * rep + r + n)) for r in range(NREF)]
        NZs = [core.knn_index(Z, k) for Z in refs]
        for K in (2, 4, 6, 8):
            lab = np.zeros(n, int)
            for c in (0, 1):
                idx = np.where(y == c)[0]; idx = idx[np.argsort(t[idx])]
                for j, part in enumerate(np.array_split(idx, K // 2)):
                    lab[part] = c * (K // 2) + j
            _, A, E0 = core.kappa_s(N, lab)
            xr = []
            for Z, NZ in zip(refs, NZs):
                lz = KMeans(K, n_init=3, random_state=0).fit_predict(Z)
                _, Az, Ez = core.kappa_s(NZ, lz); xr.append((1 - Az) / (1 - Ez))
            ref_term = float(np.mean(xr)); data_term = (1 - A) / (1 - E0)
            rows.append(dict(n=n, rep=rep, K=K, ref_term=ref_term, data_term=data_term,
                             gap=ref_term - data_term, data_bound=(K - 2) * (k + 1) / (n * (1 - E0))))
    print(n, "done", flush=True)
import pandas as pd
df = pd.DataFrame(rows)
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
df.to_csv(os.path.join(root, "results", "theory_moons_replicates.csv"), index=False)
s = df.groupby(["n", "K"]).agg(gap_mean=("gap", "mean"), gap_sd=("gap", "std"),
                               ref_mean=("ref_term", "mean"), data_mean=("data_term", "mean"),
                               data_max=("data_term", "max"), bound_min=("data_bound", "min"),
                               frac_gap_increasing=("gap", "size"))
inc = df.pivot_table(index=["n", "rep"], columns="K", values="gap")
mono = (np.diff(inc.values, axis=1) > 0).all(1)
print(s.round(4)); print("fraction of replicates with gap strictly increasing in K:",
                         pd.Series(mono, index=inc.index).groupby("n").mean().to_dict())
s.to_csv(os.path.join(root, "results", "theory_moons_replicates_summary.csv"))
