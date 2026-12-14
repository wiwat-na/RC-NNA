"""Revision 2 (R04): kappa of EVERY candidate on the observed member (also
those with fewer than two non-noise clusters, which the runner did not score)
and the number of clusters after noise -> singletons, so that the observed
member is treated exactly like a reference member (analysis.pool_arrays).
Writes <name>.obs.npz next to each stored result; checks that the stored
values are reproduced."""
import os, sys, glob, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
from ncm import core, candidates as C, data as D


def profile_all(X, specs, seed, scales):
    N = core.knn_index(X, max(scales))
    L = C.run_grid(X, N, specs, seed=seed)
    kap, kc = [], []
    for l in L:
        if l is None:
            kap.append(np.full(len(scales), np.nan)); kc.append(0); continue
        lc = core.clean_labels(l); kc.append(int(lc.max()) + 1)
        kap.append(np.zeros(len(scales)) if lc.max() == 0 else core.kappa_profile(N, lc, scales))
    return np.array(kap), np.array(kc)


def one(f):
    out = f[:-4] + ".obs.npz"
    if os.path.exists(out):
        return "cached"
    base = os.path.basename(f)
    if f.endswith(".pkl"):
        r = pickle.load(open(f, "rb"))
        parts = base[:-4].split("__")
        if parts[0] == "syn":
            X, _ = D.synthetic(parts[1], int(parts[2]), int(parts[3])); seed = int(parts[3])
        else:
            X, _ = D.benchmark(parts[1].replace("-", "/", 1), os.path.join(ROOT, "data", "raw")); seed = 0
        X = D.preprocess(X); scales = tuple(r["scales"]); specs = r["specs"]; stored = r["kap"]
    else:
        import calibration as CAL
        mode, cell, rep = base[:-4].split("__"); cell, rep = int(cell), int(rep)
        seed = 7_000_000 + 10_000 * ["fitted", "known", "power"].index(mode) + 1_000 * cell + rep
        rng = np.random.default_rng(seed)
        X = CAL.gen_alt(CAL.POWER_GRID[cell], rng)[0] if mode == "power" else CAL.gen_null(CAL.NULLS[cell], rng)
        X = D.preprocess(X); scales = CAL.SCALES
        specs = C.make_grid(X, core.knn_index(X, max(scales))); stored = np.load(f)["kap"]
    kap, kc = profile_all(X, specs, seed, scales)
    m = np.isfinite(stored).all(1)
    if not np.allclose(kap[m], stored[m], atol=1e-5):
        return f"MISMATCH {base}"
    np.savez(out, kap_all=kap, kclean=kc)
    return "ok"


if __name__ == "__main__":
    fs = []
    for sp in sys.argv[1:]:
        fs += sorted(glob.glob(os.path.join(ROOT, "results", "raw", sp, "*.pkl")))
        fs += sorted(f for f in glob.glob(os.path.join(ROOT, "results", "raw", sp, "*__*.npz"))
                     if not f.endswith(".obs.npz"))
    res = Parallel(n_jobs=4, verbose=1)(delayed(one)(f) for f in fs)
    bad = [r for r in res if r.startswith("MISMATCH")]
    print(len(fs), "files;", {k: res.count(k) for k in ("ok", "cached")}, "mismatches:", len(bad), bad[:5])
