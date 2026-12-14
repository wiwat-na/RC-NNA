"""Usage: python experiments/run_all.py {dev|test|bench} [R] [refs]"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from ncm import data as D, runner

split = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 10
refs = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("uniform", "gaussian")
if split in ("test", "bench"):  # frozen protocol (see protocol_frozen.json)
    R = {"uniform": 50, "idmatch": 20, "gaussian": 20}
    refs = ("uniform", "idmatch", "gaussian")
outdir = os.path.join(ROOT, "results", "raw", split)

if split in ("dev", "test"):
    jobs = D.synthetic_ids(D.DEV_SEEDS if split == "dev" else D.TEST_SEEDS)
elif split == "dev_R50":  # calibration check of the K=1 test on dev (null + bridges)
    jobs = [j for j in D.synthetic_ids(D.DEV_SEEDS) if j[1] in ("null", "bridges", "moons")]
else:
    jobs = [("bench", b) for b in D.BENCH]


def one(job):
    import warnings; warnings.filterwarnings("ignore")
    name = "__".join(map(str, job)).replace("/", "-")
    out = os.path.join(outdir, name + ".pkl")
    if os.path.exists(out):
        return name, "cached"
    if job[0] == "syn":
        X, y = D.synthetic(job[1], job[2], job[3]); seed = job[3]
    else:
        X, y = D.benchmark(job[1], os.path.join(ROOT, "data", "raw")); seed = 0
    X = D.preprocess(X)
    try:
        runner.run_dataset(X, y, out, refs=refs, R=R, seed=seed)
        return name, "ok"
    except Exception as e:
        return name, f"ERR {e!r}"


res = Parallel(n_jobs=4, verbose=5)(delayed(one)(j) for j in jobs)
for r in res:
    if r[1] != "ok" and r[1] != "cached":
        print(r)
print("done", len(res))
