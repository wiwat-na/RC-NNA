"""Check Proposition 3 (dimension-mismatch scaling): cross-edge fraction of a
K-cell partition x(K) ~ c (K k / n)^(1/m) for intrinsic dimension m."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sklearn.cluster import KMeans
from ncm import core
rng = np.random.default_rng(0)
out = {}
for n in (600, 2400):
    for name, X in [("segment (m=1)", np.c_[rng.uniform(0, 1, n), np.zeros(n)]),
                    ("arc in 2D (m=1)", np.c_[np.cos(t := rng.uniform(0, np.pi, n)), np.sin(t)] + rng.normal(0, .01, (n, 2))),
                    ("square (m=2)", rng.uniform(size=(n, 2))),
                    ("cube (m=3)", rng.uniform(size=(n, 3)))]:
        N = core.knn_index(X, 10)
        Ks = np.arange(2, 16)
        x = []
        for K in Ks:
            l = KMeans(K, n_init=3, random_state=0).fit_predict(X)
            x.append(1 - core.agreement(N, l))
        x = np.array(x)
        m = int(name[-2])
        f = Ks ** (1 / m) - 1
        a = (f @ x) / (f @ f)
        r2 = 1 - ((x - a * f) ** 2).sum() / ((x - x.mean()) ** 2).sum()
        # compare with the wrong (ambient d=2) and right (m) shapes
        out[f"{name}, n={n}"] = dict(m=m, a=round(float(a), 5), R2_model=round(float(r2), 4),
                                     x_K2=round(float(x[0]), 4), x_K15=round(float(x[-1]), 4))
        print(name, n, out[f"{name}, n={n}"])
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "theory_scaling.json"), "w"), indent=1)
