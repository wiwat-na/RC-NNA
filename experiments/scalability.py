"""Revision R20: empirical timing by component, one CPU core.
Each (n, d, rep) runs in a fresh process so that peak memory is per configuration.
Data: three Gaussian blobs (separation 6 SD). total_R50 = observed graph+grid+score
+ 50 x (time of one complete reference run)."""
import os, sys, time, json, subprocess, resource, platform
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def one(n, d, rep):
    import warnings; warnings.filterwarnings("ignore")
    import numpy as np
    from ncm import core, candidates as C
    rng = np.random.default_rng(rep)
    y = rng.integers(0, 3, n); X = rng.normal(size=(n, d)); X[:, 0] += 6 * y
    X = (X - X.mean(0)) / X.std(0)
    S = core.scales_for(n, (5, 10, 20, 40))
    t = time.perf_counter(); N = core.knn_index(X, max(S)); tg = time.perf_counter() - t
    specs = C.make_grid(X, N)
    t = time.perf_counter(); L = C.run_grid(X, N, specs, seed=0); tgr = time.perf_counter() - t
    t = time.perf_counter()
    for l in L:
        if l is not None and C.n_clusters(l) >= 2:
            core.kappa_profile(N, core.clean_labels(l), S)
    ts = time.perf_counter() - t
    t = time.perf_counter(); Z = core.ref_uniform_pca(X, rng); trg = time.perf_counter() - t
    t = time.perf_counter()
    Z = core.ref_uniform_pca(X, rng); NZ = core.knn_index(Z, max(S)); LZ = C.run_grid(Z, NZ, specs, seed=0)
    for l in LZ:
        if l is not None:
            lc = core.clean_labels(l)
            if lc.max() > 0:
                core.kappa_profile(NZ, lc, S)
    tr = time.perf_counter() - t
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return dict(n=n, d=d, rep=rep, graph=tg, grid=tgr, score=ts, refgen=trg, per_ref=tr,
                total_R50=tg + tgr + ts + 50 * tr, mem_mb=mem)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        print(json.dumps(one(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])))); sys.exit()
    import pandas as pd
    rows = []
    for n in (300, 600, 1500, 3000):
        for d in (2, 10, 50):
            for rep in range(3):
                out = subprocess.run([sys.executable, __file__, str(n), str(d), str(rep)], capture_output=True, text=True)
                rows.append(json.loads(out.stdout.strip().splitlines()[-1])); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "scalability.csv"), index=False)
    cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][:1]
    open(os.path.join(ROOT, "results", "scalability_hardware.txt"), "w").write(
        f"{cpu[0] if cpu else platform.processor()}, one thread, Linux container, 15 GB RAM")
