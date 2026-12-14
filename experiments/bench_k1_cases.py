"""Revision 3 (B06-B07): per-data-set analysis of the benchmark data sets on which
RC-NNA reported K=1. For each: T0, Monte Carlo p, which gate fired (T0<=0 or p>alpha),
the candidate RC-NNA would have selected without the K=1 gate, its K and ARI, and the
oracle ARI. Writes results/bench_k1_cases.csv."""
import os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from ncm import analysis as A

S = pd.read_csv(os.path.join(ROOT, "results", "bench_selections.csv"))
nc = S[S.method == "NC_combined"].set_index("dataset")
nok = S[S.method == "NC_combined_noKtest"].set_index("dataset")
rows = []
for ds in nc.index[nc.false_K1.astype(bool)]:
    res = A.load(os.path.join(ROOT, "results", "raw", "bench", ds + ".pkl"))
    sel, p, maxg, T0 = A.select_nc(res, "uniform", R=50, return_parts=True)
    T, sel0, gam = A.pool_scores(res, "uniform", R=50)
    names = res.get("cand_names") or res.get("names") or res.get("candidates")
    cand = names[sel0] if (names is not None and sel0 >= 0) else ""
    rows.append(dict(dataset=ds.replace("bench__", ""), n=int(res.get("n", len(res.get("y", []))) or 0),
                     K_true=int(nc.loc[ds, "K_true"]), T0=T0, p=p,
                     gate=("no eligible candidate" if sel0 < 0 else ("T0<=0" if T0 <= 0 else "p>alpha")),
                     cand_noK=cand, algo_noK=nok.loc[ds, "algo"], K_noK=int(nok.loc[ds, "K_sel"]),
                     ari_noK=nok.loc[ds, "ari"], oracle=nc.loc[ds, "oracle"],
                     regret_K1=nc.loc[ds, "regret"], regret_noK=nok.loc[ds, "regret"],
                     ref_quantile_T0=float(np.mean(T[1:] < T0))))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "results", "bench_k1_cases.csv"), index=False)
print(out.to_string())
