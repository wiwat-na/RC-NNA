"""Revision 2, R21: independent re-run of a random sample of the raw results.
Re-computes, from the generators and the frozen protocol, a random 10% of the
test/benchmark data sets and a random 2% of the calibration data sets into a
temporary directory and compares every stored array with the stored result
(absolute tolerance 1e-8 for kappa, ARI and baseline scores; running times are
ignored).  Writes results/rerun_check.json.
Usage: python experiments/rerun_check.py [n_jobs] [frac_main] [frac_calib] [output_name] [sample_seed]"""
import os, sys, glob, json, pickle, tempfile
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
from ncm import data as D, runner

FROZEN_R = {"uniform": 50, "idmatch": 20, "gaussian": 20}


def cmp(a, b, path=""):
    """Return list of mismatching keys (recursive over dicts)."""
    bad = []
    if isinstance(a, dict):
        for k in a:
            if k == "time":
                continue
            if k not in b:
                bad.append(path + "/" + str(k) + " (missing)"); continue
            bad += cmp(a[k], b[k], path + "/" + str(k))
        return bad
    try:
        A, B = np.asarray(a), np.asarray(b)
        if A.dtype.kind in "fc" or B.dtype.kind in "fc":
            ok = A.shape == B.shape and np.allclose(A.astype(float), B.astype(float), atol=1e-8, equal_nan=True)
        else:
            ok = A.shape == B.shape and bool(np.all(A == B))
    except Exception:
        ok = a == b
    return [] if ok else [path]


def main_one(p, tmp):
    name = os.path.basename(p)[:-4]; parts = name.split("__")
    if parts[0] == "syn":
        X, y = D.synthetic(parts[1], int(parts[2]), int(parts[3])); seed = int(parts[3])
    else:
        X, y = D.benchmark(parts[1].replace("-", "/", 1), os.path.join(ROOT, "data", "raw")); seed = 0
    X = D.preprocess(X)
    out = os.path.join(tmp, name + ".pkl")
    runner.run_dataset(X, y, out, refs=("uniform", "idmatch", "gaussian"), R=FROZEN_R, seed=seed)
    return name, cmp(pickle.load(open(p, "rb")), pickle.load(open(out, "rb")))


def calib_one(f, tmp):
    import calibration as CAL
    mode, cell, rep = os.path.basename(f)[:-4].split("__")
    CAL.run_one(mode, int(cell), int(rep), tmp)
    a, b = np.load(f), np.load(os.path.join(tmp, os.path.basename(f)))
    bad = [k for k in a.files if k != "time" and not cmp(a[k], b[k]) == []]
    return os.path.basename(f), bad


if __name__ == "__main__":
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    fm = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
    fc = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
    out_name = sys.argv[4] if len(sys.argv) > 4 else "rerun_check.json"
    rseed = int(sys.argv[5]) if len(sys.argv) > 5 else 20261212
    rng = np.random.default_rng(rseed)
    main = sorted(glob.glob(os.path.join(ROOT, "results/raw/test/*.pkl")) + glob.glob(os.path.join(ROOT, "results/raw/bench/*.pkl")))
    calib = sorted(g for g in glob.glob(os.path.join(ROOT, "results/raw/calib/*__*.npz")) if os.path.basename(g).count(".") == 1)
    sm = list(rng.choice(main, int(round(fm * len(main))), replace=False))
    sc = list(rng.choice(calib, int(round(fc * len(calib))), replace=False))
    tmp = tempfile.mkdtemp(prefix="rerun_")
    jobs = [delayed(main_one)(p, tmp) for p in sm] + [delayed(calib_one)(f, tmp) for f in sc]
    res = Parallel(n_jobs=nj, verbose=5)(jobs)
    rep = {"seed": rseed, "python": sys.executable, "main_sample": len(sm), "main_total": len(main), "calib_sample": len(sc),
           "calib_total": len(calib), "tolerance": 1e-8,
           "mismatches": {n: b for n, b in res if b}, "checked": [n for n, _ in res]}
    rep["n_identical"] = sum(1 for _, b in res if not b)
    json.dump(rep, open(os.path.join(ROOT, "results", out_name), "w"), indent=1)
    print(rep["n_identical"], "of", len(res), "identical;", len(rep["mismatches"]), "with differences")
    for n, b in list(rep["mismatches"].items())[:20]:
        print(n, b[:8])
