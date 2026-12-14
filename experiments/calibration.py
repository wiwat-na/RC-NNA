"""Null calibration and power study requested in the revision report (R16).

Usage: python experiments/calibration.py {fitted|known|power} [n_jobs]

fitted : 5 null families x 500 datasets; frozen RC-NNA protocol (uniform
         PCA-box reference fitted to the observed data, R = 50).
known  : 5 null families x 100 datasets; the R = 50 references are drawn
         from the TRUE generating distribution and preprocessed exactly like
         the observed data, so the pool is exchangeable (Theorem 6 holds
         exactly).  Sanity check of the rank test itself.
power  : pre-registered grid of alternatives (see CALIBRATION_DESIGN below),
         30 datasets per cell, frozen protocol as in `fitted`.

Everything (grid, seeds, R, n) is fixed here BEFORE any run; see
results/calibration_design.json, written on first launch.
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
from sklearn.datasets import make_moons, make_circles
from ncm import core, candidates as C, baselines as B, data as D

N = 600
R = 50
SCALES = (5, 10, 20, 40)
NULLS = ["uniform2", "uniform5", "gauss2", "aniso_gauss10", "t3_2"]
N_FITTED, N_KNOWN, N_POWER = 500, 100, 30
POWER_GRID = (
    [dict(kind="mix2", delta=dl, d=d, w=w, bg=bg)
     for dl in (1.5, 2.5, 3.5, 5.0) for d in (2, 10) for w in (0.5, 0.2) for bg in (0.0, 0.1)]
    + [dict(kind="moons", noise=0.1), dict(kind="moons", noise=0.2),
       dict(kind="circles", noise=0.05), dict(kind="circles", noise=0.1)])
CALIBRATION_DESIGN = dict(
    n=N, R=R, scales=SCALES, alpha=0.05, tau=0.95, nulls=NULLS,
    n_fitted_per_family=N_FITTED, n_known_per_family=N_KNOWN, n_power_per_cell=N_POWER,
    power_grid=POWER_GRID,
    null_definitions=dict(uniform2="U[0,1]^2", uniform5="U[0,1]^5", gauss2="N(0,I_2)",
                          aniso_gauss10="N(0, diag(linspace(1,3,10))^2)", t3_2="iid t_3, d=2"),
    mix2_definition="two isotropic Gaussians N(0,I_d) and N(delta*e1, I_d), weights (w,1-w); "
                    "bg = fraction of points replaced by uniform noise on the data's bounding box",
    seeds="dataset seed = 7_000_000 + 10_000*mode_id + 1_000*cell + rep; reference seed = dataset seed + 500_000",
    frozen_at="2026-12-12, before any calibration run")


def gen_null(kind, rng, n=N):
    if kind == "uniform2":
        return rng.uniform(size=(n, 2))
    if kind == "uniform5":
        return rng.uniform(size=(n, 5))
    if kind == "gauss2":
        return rng.normal(size=(n, 2))
    if kind == "aniso_gauss10":
        return rng.normal(size=(n, 10)) * np.linspace(1, 3, 10)
    if kind == "t3_2":
        return rng.standard_t(3, size=(n, 2))
    raise ValueError(kind)


def gen_alt(cfg, rng, n=N):
    if cfg["kind"] == "mix2":
        d = cfg["d"]; n1 = int(round(cfg["w"] * n))
        X = rng.normal(size=(n, d)); X[n1:, 0] += cfg["delta"]
        y = np.r_[np.zeros(n1, int), np.ones(n - n1, int)]
        nb = int(round(cfg["bg"] * n))
        if nb:
            idx = rng.choice(n, nb, replace=False)
            X[idx] = rng.uniform(X.min(0), X.max(0), size=(nb, d)); y[idx] = 2
        return X, y
    rs = int(rng.integers(2 ** 31))
    if cfg["kind"] == "moons":
        return make_moons(n, noise=cfg["noise"], random_state=rs)
    return make_circles(n, noise=cfg["noise"], factor=0.5, random_state=rs)


def _profile(Z, specs, seed):
    NZ = core.knn_index(Z, max(SCALES))
    L = C.run_grid(Z, NZ, specs, seed=seed)
    kap, lw = [], []
    for l in L:
        if l is None:
            kap.append(np.full(len(SCALES), np.nan)); lw.append(np.nan); continue
        lc = core.clean_labels(l)
        kap.append(np.zeros(len(SCALES)) if lc.max() == 0 else core.kappa_profile(NZ, lc, SCALES))
        lw.append(B.log_wss(Z, lc))
    ok = np.array([l is not None and C.n_clusters(l) >= 2 for l in L])
    return np.array(kap), np.array(lw), ok, B.log_wss(Z, np.zeros(len(Z), int))


def run_one(mode, cell, rep, outdir):
    out = os.path.join(outdir, f"{mode}__{cell}__{rep:04d}.npz")
    if os.path.exists(out):
        return "cached"
    mode_id = ["fitted", "known", "power"].index(mode)
    seed = 7_000_000 + 10_000 * mode_id + 1_000 * cell + rep
    rng = np.random.default_rng(seed)
    t0 = time.time()
    if mode == "power":
        X, y = gen_alt(POWER_GRID[cell], rng)
    else:
        X = gen_null(NULLS[cell], rng)
    X = D.preprocess(X)
    N0 = core.knn_index(X, max(SCALES))
    specs = C.make_grid(X, N0)
    k0, lw0, ok0, lw10 = _profile(X, specs, seed)
    rr = np.random.default_rng(seed + 500_000)
    kR, lwR, lw1R = [], [], []
    for r in range(R):
        if mode == "known":
            Z = D.preprocess(gen_null(NULLS[cell], rr))
        else:
            Z = core.ref_uniform_pca(X, rr)
        k, lw, _, lw1 = _profile(Z, specs, seed)
        kR.append(k); lwR.append(lw); lw1R.append(lw1)
    np.savez_compressed(out + ".tmp.npz", kap=k0.astype(np.float32), ok=ok0,
                        kapR=np.array(kR, np.float32), logW=lw0, logW1=lw10,
                        logWR=np.array(lwR, np.float32), logW1R=np.array(lw1R),
                        Keff=np.array([s.get("K", -1) for s in specs]),
                        algo=np.array([s["algo"] for s in specs]), time=time.time() - t0)
    os.replace(out + ".tmp.npz", out)
    return "ok"


if __name__ == "__main__":
    mode = sys.argv[1]
    nj = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    outdir = os.path.join(ROOT, "results", "raw", "calib")
    os.makedirs(outdir, exist_ok=True)
    dpath = os.path.join(ROOT, "results", "calibration_design.json")
    if not os.path.exists(dpath):
        json.dump(CALIBRATION_DESIGN, open(dpath, "w"), indent=1)
    if mode == "fitted":
        jobs = [(c, r) for r in range(N_FITTED) for c in range(len(NULLS))]
    elif mode == "known":
        jobs = [(c, r) for r in range(N_KNOWN) for c in range(len(NULLS))]
    else:
        jobs = [(c, r) for r in range(N_POWER) for c in range(len(POWER_GRID))]
    res = Parallel(n_jobs=nj, verbose=2)(delayed(run_one)(mode, c, r, outdir) for c, r in jobs)
    print(mode, "done", {k: res.count(k) for k in set(res)})
