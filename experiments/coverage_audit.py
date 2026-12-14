"""Revision 3 (A04): baseline coverage with one explicit definition.
coverage(b) = for each structured data set, (# valid candidates with a finite
score of b) / (# valid candidates), averaged over data sets.  Valid = at least
two non-noise clusters on the observed data.  'density' restricts numerator
and denominator to the 8 DBSCAN/HDBSCAN candidates (data sets with no valid
density candidate are skipped).  Common support (common_support.py) uses the
same denominator.  Writes results/baseline_coverage_audit.csv."""
import os, sys, glob
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from ncm import analysis as A
from common_support import base_scores, BASES

rows = []
for split in ("test", "bench"):
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "raw", split, "*.pkl"))):
        r = A.load(p)
        if r["K_true"] == 1:
            continue
        ok = r["ok"]; dens = np.array([s["algo"] in ("dbscan", "hdbscan") for s in r["specs"]])
        _, gam = A.gamma_pool(r, "uniform"); nc = np.isfinite(gam[0])
        for b, v in base_scores(r).items():
            f = np.isfinite(v) & ok
            rows.append(dict(split=split, dataset=os.path.basename(p)[:-4], baseline=b,
                             cov=f.sum() / ok.sum(),
                             cov_density=(f & dens).sum() / (ok & dens).sum() if (ok & dens).any() else np.nan,
                             common=(f & nc).sum() / ok.sum()))
D = pd.DataFrame(rows)
T = D.groupby(["baseline", "split"])[["cov", "cov_density", "common"]].mean().unstack("split")
T.to_csv(os.path.join(ROOT, "results", "baseline_coverage_audit.csv"))
pd.set_option("display.width", 200); print(T.round(3))
