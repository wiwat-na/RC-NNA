"""Revision 2 (R04): number of non-noise clusters of every candidate on every
calibration reference member, so that the validity rule "at least two
non-noise clusters" can be applied identically to the observed member and to
every reference member (analysis.pool_arrays). The calibration runs stored
this count only for the observed data (field `ok`). Only the density-based
candidates (dbscan, hdbscan) can return fewer clusters than requested, so
only they are re-run; their kappa profile is checked against the stored
value. Writes <name>.refk.npz with refK (R, C) next to each calibration file.
Usage: python calib_ref_keff.py [n_jobs]"""
import os, sys, glob
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
from ncm import core, candidates as C, data as D
import calibration as CAL

DENS = ("dbscan", "hdbscan")


def one(f):
    out = f[:-4] + ".refk.npz"
    if os.path.exists(out):
        return "cached"
    mode, cell, rep = os.path.basename(f)[:-4].split("__"); cell, rep = int(cell), int(rep)
    seed = 7_000_000 + 10_000 * ["fitted", "known", "power"].index(mode) + 1_000 * cell + rep
    rng = np.random.default_rng(seed)
    X = CAL.gen_alt(CAL.POWER_GRID[cell], rng)[0] if mode == "power" else CAL.gen_null(CAL.NULLS[cell], rng)
    X = D.preprocess(X)
    specs = C.make_grid(X, core.knn_index(X, max(CAL.SCALES)))
    z = np.load(f); kapR = z["kapR"]
    di = [i for i, s in enumerate(specs) if s["algo"] in DENS]
    sub = [specs[i] for i in di]
    refK = np.array([[s.get("K", -1) for s in specs]] * CAL.R)
    rr = np.random.default_rng(seed + 500_000)
    bad = 0
    for r in range(CAL.R):
        Z = D.preprocess(CAL.gen_null(CAL.NULLS[cell], rr)) if mode == "known" else core.ref_uniform_pca(X, rr)
        NZ = core.knn_index(Z, max(CAL.SCALES))
        L = C.run_grid(Z, NZ, sub, seed=seed)
        for i, l in zip(di, L):
            if l is None:
                refK[r, i] = 0; continue
            refK[r, i] = C.n_clusters(l)
            if r < 2:   # reproducibility check on the first two references
                lc = core.clean_labels(l)
                k = np.zeros(len(CAL.SCALES)) if lc.max() == 0 else core.kappa_profile(NZ, lc, CAL.SCALES)
                if not np.allclose(k, kapR[r, i], atol=1e-4, equal_nan=True):
                    bad += 1
    if bad:
        return f"MISMATCH {os.path.basename(f)} {bad}"
    np.savez(out, refK=refK)
    return "ok"


if __name__ == "__main__":
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    fs = sorted(g for g in glob.glob(os.path.join(ROOT, "results", "raw", "calib", "*__*.npz"))
                if os.path.basename(g).count(".") == 1)
    res = Parallel(n_jobs=nj, verbose=5)(delayed(one)(f) for f in fs)
    from collections import Counter
    print(Counter(r.split()[0] for r in res))
    print([r for r in res if r.startswith("MISMATCH")][:20])
