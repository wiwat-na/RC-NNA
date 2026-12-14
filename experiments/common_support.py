"""Revision 2, R13: pairwise common-support comparison.
For every structured test/benchmark data set and every baseline b, the support
S_b is the set of candidates that BOTH b and RC-NNA can score on the observed
data (b finite and the candidate valid for RC-NNA).  On S_b we recompute
  - the oracle ARI (best ARI in S_b),
  - the baseline's selection (argmax of b over S_b),
  - RC-NNA selection-only (combined rule without the K=1 test) on S_b,
  - RC-NNA full rule (with the K=1 test) on S_b; the candidate set is
    restricted identically for every pool member (same candidate indices),
    a K=1 report counts as ARI 0.
Regret = oracle(S_b) - ARI(selected).  Data sets with empty S_b are counted
and dropped for that baseline.  Statistics as in stats.py: synthetic unit =
family-configuration (mean over seeds), benchmark unit = data set; two-sided
Wilcoxon (zsplit) with Holm adjustment over baselines, bootstrap CI.
Writes results/common_support_rows.csv and results/common_support_summary.csv.
The primary (frozen) analysis is unchanged; this is a secondary analysis."""
import os, sys, glob
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from ncm import analysis as A
from stats import holm, boot_ci

BASES = ["dunn_nn", "cvnn", "dbcv", "wcnn", "silhouette", "davies_bouldin", "calinski_harabasz",
         "dunn", "dsi", "s_dbw", "modularity", "gap_statistic"]


def base_scores(r):
    b, ok = r["base"], r["ok"]
    out = {k: np.where(ok, b[k], np.nan) for k in BASES if k in b}
    if "cvnn_sep" in b:
        sep, com = b["cvnn_sep"], b["cvnn_com"]
        out["cvnn"] = np.where(ok, -(sep / np.nanmax(sep) + com / np.nanmax(com)), np.nan)
    rf = r["ref"]["uniform"]
    out["gap_statistic"] = np.where(ok, np.nanmean(rf["logW"], 0) - r["logW"], np.nan)
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


def first_argmax(v):
    return int(np.nanargmax(v)) if np.isfinite(v).any() else -1


def one(p):
    r = A.load(p)
    if r["K_true"] == 1:
        return []
    name = os.path.basename(p)[:-4]
    _, gam = A.gamma_pool(r, "uniform")
    nc_ok = np.isfinite(gam[0])
    rows = []
    for b, v in base_scores(r).items():
        S = nc_ok & np.isfinite(v)
        if not S.any():
            rows.append(dict(dataset=name, baseline=b, n_support=0)); continue
        idx = np.where(S)[0]
        oracle = float(np.nanmax(r["ari"][S]))
        jb = idx[first_argmax(v[S])]
        rr = dict(r); keep = S
        rr["ok"] = r["ok"] & keep
        rr["kap"] = np.where(keep[:, None], r["kap"], np.nan)
        rr["kap_all"] = np.where(keep[:, None], r["kap_all"], np.nan)
        rr["ref"] = {t: dict(w, kap=np.where(keep[None, :, None], w["kap"], np.nan)) for t, w in r["ref"].items()}
        s_sel = A.select_nc(rr, "uniform", test="none")[0]
        s_full = A.select_nc(rr, "uniform")[0]
        a = lambda s: 0.0 if s < 0 else float(r["ari"][s])
        rows.append(dict(dataset=name, baseline=b, n_support=int(S.sum()), n_candidates=len(S),
                         oracle=oracle, ari_base=a(jb), ari_nc_sel=a(s_sel), ari_nc_full=a(s_full),
                         reg_base=oracle - a(jb), reg_nc_sel=oracle - a(s_sel), reg_nc_full=oracle - a(s_full),
                         nc_full_K1=s_full < 0))
    return rows


def main():
    paths = sorted(glob.glob(os.path.join(ROOT, "results/raw/test/*.pkl")) +
                   glob.glob(os.path.join(ROOT, "results/raw/bench/*.pkl")))
    df = pd.DataFrame([x for p in paths for x in one(p)])
    df["split"] = np.where(df.dataset.str.startswith("syn"), "test", "bench")
    df["unit"] = df.dataset.map(lambda s: "__".join(s.split("__")[:3]) if s.startswith("syn") else s)
    df.to_csv(os.path.join(ROOT, "results/common_support_rows.csv"), index=False)
    out = []
    for split in ("test", "bench"):
        for b in BASES:
            d0 = df[(df.split == split) & (df.baseline == b)]
            empty = int((d0.n_support == 0).sum()); d0 = d0[d0.n_support > 0]
            U = d0.groupby("unit")[["reg_base", "reg_nc_sel", "reg_nc_full", "oracle", "ari_base",
                                     "ari_nc_full", "n_support"]].mean()
            for var in ("sel", "full"):
                diff = U[f"reg_nc_{var}"] - U["reg_base"]
                pv = wilcoxon(diff, zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
                lo, hi = boot_ci(diff)
                out.append(dict(split=split, baseline=b, rcnna=var, n_datasets=len(d0), n_empty=empty,
                                n_units=len(U), support_frac=float((d0.n_support / d0.n_candidates).mean()),
                                oracle_ari=U.oracle.mean(), ari_base=U.ari_base.mean(),
                                ari_nc=(U.oracle - U[f"reg_nc_{var}"]).mean(),
                                regret_base=U.reg_base.mean(), regret_nc=U[f"reg_nc_{var}"].mean(),
                                mean_diff=diff.mean(), ci_lo=lo, ci_hi=hi, nc_better=int((diff < 0).sum()),
                                ties=int((diff == 0).sum()), nc_worse=int((diff > 0).sum()), p=pv))
    S = pd.DataFrame(out)
    S["p_holm"] = np.nan
    for (sp, var), g in S.groupby(["split", "rcnna"]):
        S.loc[g.index, "p_holm"] = holm(g.p.values)
    S.to_csv(os.path.join(ROOT, "results/common_support_summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
