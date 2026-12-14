"""Synthetic families (8 x 5 configs x 10 seeds) and benchmark datasets from
the clustering-data-v1 suite (Gagolewski et al., v1.2.0)."""
import gzip, hashlib, json, os, urllib.request
import numpy as np
from sklearn.datasets import make_blobs, make_moons, make_circles

N_SYN = 600
DEV_SEEDS = (0, 1, 2)
TEST_SEEDS = (3, 4, 5, 6, 7, 8, 9)


def _blobs(rng, K, d=2, std=1.0, sep=None, sizes=None, n=N_SYN):
    sep = sep or 6.0
    # random centres with a minimum separation
    for _ in range(1000):
        C = rng.uniform(-sep * K ** (1 / d), sep * K ** (1 / d), size=(K, d))
        D = np.linalg.norm(C[:, None] - C[None], axis=-1) + np.eye(K) * 1e9
        if D.min() > sep:
            break
    sizes = sizes if sizes is not None else [n // K] * K
    stds = np.broadcast_to(np.asarray(std, float), (K,))
    X = np.vstack([rng.normal(C[a], stds[a], size=(sizes[a], d)) for a in range(K)])
    y = np.repeat(np.arange(K), sizes)
    return X, y


def _bridge(rng, frac, n=N_SYN):
    nb = int(n * frac)
    m = (n - nb) // 2
    A = rng.normal([-4, 0], 1.0, size=(m, 2))
    B = rng.normal([4, 0], 1.0, size=(n - nb - m, 2))
    t = rng.uniform(-3, 3, nb)
    Br = np.c_[t, rng.normal(0, 0.25, nb)]
    X = np.vstack([A, B, Br])
    y = np.r_[np.zeros(m, int), np.ones(n - nb - m, int), (t > 0).astype(int)]
    return X, y


SYN_FAMILIES = {
    "blobs": [dict(K=2), dict(K=3), dict(K=4), dict(K=6), dict(K=8)],
    "unequal_blobs": [dict(sizes=[400, 200]), dict(sizes=[420, 120, 60]),
                      dict(sizes=[300, 150, 80, 40, 30]), dict(sizes=[500, 50, 50]),
                      dict(sizes=[240, 120, 120, 60, 30, 30])],
    "moons": [dict(noise=0.03), dict(noise=0.05), dict(noise=0.07),
              dict(noise=0.09), dict(noise=0.11)],
    "circles": [dict(noise=0.02, factor=0.3), dict(noise=0.04, factor=0.4),
                dict(noise=0.04, factor=0.5), dict(noise=0.06, factor=0.5),
                dict(noise=0.05, factor=0.6)],
    "density": [dict(std=[0.3, 1.0, 2.0]), dict(std=[0.5, 1.5]), dict(std=[0.25, 0.5, 1.0, 2.0]),
                dict(std=[0.3, 0.3, 2.0]), dict(std=[0.2, 0.6, 1.2, 1.2, 2.0])],
    "bridges": [dict(frac=0.02), dict(frac=0.05), dict(frac=0.08), dict(frac=0.12), dict(frac=0.16)],
    "null": [dict(kind="uniform2"), dict(kind="gauss2"), dict(kind="t3_2"),
             dict(kind="uniform5"), dict(kind="gauss10")],
    "highdim": [dict(K=3, d=10), dict(K=5, d=10), dict(K=3, d=20), dict(K=5, d=20), dict(K=4, d=50)],
}


def synthetic(family, cfg_id, seed):
    cfg = SYN_FAMILIES[family][cfg_id]
    rng = np.random.default_rng(10_000 * (list(SYN_FAMILIES).index(family) + 1) + 100 * cfg_id + seed)
    rs = int(rng.integers(2 ** 31))
    if family == "blobs":
        X, y = _blobs(rng, cfg["K"])
    elif family == "unequal_blobs":
        s = cfg["sizes"]
        X, y = _blobs(rng, len(s), sizes=s)
    elif family == "moons":
        X, y = make_moons(N_SYN, noise=cfg["noise"], random_state=rs)
    elif family == "circles":
        X, y = make_circles(N_SYN, noise=cfg["noise"], factor=cfg["factor"], random_state=rs)
    elif family == "density":
        std = cfg["std"]
        X, y = _blobs(rng, len(std), std=std, sep=4 * max(std) + 2)
    elif family == "bridges":
        X, y = _bridge(rng, cfg["frac"])
    elif family == "null":
        k = cfg["kind"]
        if k == "uniform2":
            X = rng.uniform(size=(N_SYN, 2))
        elif k == "gauss2":
            X = rng.normal(size=(N_SYN, 2))
        elif k == "t3_2":
            X = rng.standard_t(3, size=(N_SYN, 2))
        elif k == "uniform5":
            X = rng.uniform(size=(N_SYN, 5))
        else:
            X = rng.normal(size=(N_SYN, 10)) * np.linspace(1, 3, 10)
        y = np.zeros(N_SYN, int)
    elif family == "highdim":
        X, y = _blobs(rng, cfg["K"], d=cfg["d"], sep=8.0)
    return X, y


def synthetic_ids(seeds):
    return [("syn", f, c, s) for f in SYN_FAMILIES for c in range(5) for s in seeds]


# ------------------------------------------------------------------ benchmark
BENCH_BASE = "https://raw.githubusercontent.com/gagolews/clustering-data-v1/v1.2.0"
BENCH = ("fcps/atom fcps/chainlink fcps/engytime fcps/hepta fcps/lsun fcps/target fcps/tetra "
         "fcps/twodiamonds fcps/wingnut sipu/a1 sipu/a2 sipu/a3 sipu/aggregation sipu/compound "
         "sipu/d31 sipu/flame sipu/jain sipu/pathbased sipu/r15 sipu/s1 sipu/s2 sipu/s3 sipu/s4 "
         "sipu/spiral sipu/unbalance uci/ecoli uci/glass uci/ionosphere uci/sonar uci/statlog "
         "uci/wdbc uci/wine uci/yeast other/iris other/chameleon_t4_8k other/square "
         "graves/dense graves/line graves/parabolic graves/ring graves/zigzag wut/circles "
         "wut/cross wut/smile wut/stripes wut/x2 wut/z2 wut/twosplashes wut/isolation").split()
N_MAX_BENCH = 1500


def _fetch(path, rawdir):
    os.makedirs(rawdir, exist_ok=True)
    fn = os.path.join(rawdir, path.replace("/", "__"))
    if not os.path.exists(fn):
        urllib.request.urlretrieve(f"{BENCH_BASE}/{path}", fn)
    with open(fn, "rb") as f:
        b = f.read()
    return gzip.decompress(b), hashlib.sha256(b).hexdigest()


def benchmark(name, rawdir, manifest=None):
    """Load X, labels0; drop reference-noise points (label 0); subsample to
    N_MAX_BENCH with a fixed seed; drop constant columns; add tiny jitter-free
    de-duplication is NOT done (ties handled by index tie-breaking)."""
    xb, hx = _fetch(name + ".data.gz", rawdir)
    lb, hl = _fetch(name + ".labels0.gz", rawdir)
    X = np.loadtxt(xb.decode().splitlines(), ndmin=2)
    y = np.loadtxt(lb.decode().splitlines(), dtype=int)
    keep = y > 0
    X, y = X[keep], y[keep] - 1
    n_orig = len(X)
    if len(X) > N_MAX_BENCH:
        idx = np.sort(np.random.default_rng(12345).choice(len(X), N_MAX_BENCH, replace=False))
        X, y = X[idx], y[idx]
    X = X[:, X.std(0) > 0]
    if manifest is not None:
        manifest[name] = dict(url=f"{BENCH_BASE}/{name}.data.gz", sha256_data=hx, sha256_labels=hl,
                              n_used=len(X), n_after_noise_removal=n_orig, d=X.shape[1],
                              K_true=int(len(np.unique(y))), license="research use; see suite README")
    return X, y


def preprocess(X):
    """Pre-specified preprocessing: z-score each feature."""
    X = np.asarray(X, float)
    s = X.std(0)
    s[s == 0] = 1
    return (X - X.mean(0)) / s
