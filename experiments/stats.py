"""Statistical analysis on the frozen test set.
Usage: python experiments/stats.py  (needs results/raw/test and results/raw/bench)"""
import os, sys, glob, json, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from ncm import analysis as A

OUT = os.path.join(ROOT, "results")
PRIMARY = "NC_combined"
COMPARATORS = ["dunn_nn", "cvnn", "dbcv", "wcnn", "silhouette", "davies_bouldin", "calinski_harabasz",
               "dunn", "dsi", "s_dbw", "modularity", "gap_statistic"]
ABLATIONS = ["abl_A_raw", "abl_kappa_k10", "abl_kappa_multiscale", "abl_gamma_only", "abl_edge_ami",
             "abl_AH_calibrated", "NC_combined_gaussian", "NC_combined_idmatch", "NC_combined_noKtest"]


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def boot_ci(d, B=10000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    m = rng.choice(d, (B, len(d))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def unit_table(df):
    """Synthetic: average over seeds within family-config first (unit = config);
    benchmark: unit = dataset."""
    d = df[~df.null].copy()
    d["unit"] = d.dataset.map(lambda s: "__".join(s.split("__")[:3]) if s.startswith("syn") else s)
    return d.pivot_table(index="unit", columns="method", values="regret", aggfunc="mean")


def compare(P, label):
    rows = []
    for m in COMPARATORS + ABLATIONS:
        if m not in P:
            continue
        d = (P[PRIMARY] - P[m]).dropna()
        p2 = wilcoxon(d, zero_method="zsplit").pvalue if (d != 0).any() else 1.0
        p_worse = wilcoxon(d, zero_method="zsplit", alternative="greater").pvalue if (d != 0).any() else 1.0
        lo, hi = boot_ci(d)
        rows.append(dict(set=label, comparator=m, n_units=len(d), mean_regret_NC=P[PRIMARY].mean(),
                         mean_regret_comp=P[m].mean(), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                         NC_better=(d < 0).sum(), ties=(d == 0).sum(), NC_worse=(d > 0).sum(),
                         p_two_sided=p2, p_NC_worse=p_worse))
    R = pd.DataFrame(rows)
    R["p_holm_comparators"] = np.nan
    mask = R.comparator.isin(COMPARATORS)
    R.loc[mask, "p_holm_comparators"] = holm(R.loc[mask, "p_two_sided"])
    meths = [PRIMARY] + [m for m in COMPARATORS if m in P]
    X = P[meths].dropna()
    fr = friedmanchisquare(*[X[m] for m in meths])
    ranks = X.rank(axis=1).mean().sort_values()
    return R, dict(set=label, friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue),
                   n_units=len(X), mean_ranks=ranks.round(3).to_dict())


def main():
    res = {}
    allR = []
    for split, R in (("test", None), ("bench", None)):
        paths = sorted(glob.glob(os.path.join(ROOT, "results", "raw", split, "*.pkl")))
        if not paths:
            continue
        df = A.evaluate(paths, R=R, alpha=0.05)
        df.to_csv(os.path.join(OUT, f"{split}_selections.csv"), index=False)
        P = unit_table(df)
        Rt, fr = compare(P, split)
        allR.append(Rt); res[split] = fr
        # null calibration (H1) at several alpha
        if df.null.any():
            cal = []
            for p in paths:
                r = A.load(p)
                if r["K_true"] != 1:
                    continue
                for ref in ("uniform", "idmatch", "gaussian"):
                    if ref in r["ref"]:
                        _, pv, _ = A.select_nc(r, ref, test="p")
                        cal.append(dict(dataset=os.path.basename(p)[:-4], ref=ref, p=pv))
            C = pd.DataFrame(cal); C["cfg"] = C.dataset.str.split("__").str[2]
            C.to_csv(os.path.join(OUT, f"{split}_null_pvalues.csv"), index=False)
            cal_t = C.groupby(["ref", "cfg"]).p.agg(lambda p: [(p <= a).mean() for a in (0.01, 0.05, 0.10)])
            res[split + "_null_rejection_rate_by_cfg(alpha .01,.05,.10)"] = {f"{k[0]}|{k[1]}": v for k, v in cal_t.items()}
            res[split + "_null_K1_rate"] = df[df.null].groupby("method").correct_K1.mean().round(3).to_dict()
        res[split + "_false_K1_on_structured"] = df[~df.null].groupby("method").false_K1.mean().round(3).to_dict()
        # H2: kappa vs A raw on unequal blobs
        if split == "test":
            u = P.loc[[i for i in P.index if "unequal" in i]]
            d = u["abl_kappa_multiscale"] - u["abl_A_raw"]
            res["H2_unequal_kappa_minus_Araw"] = dict(mean=float(d.mean()), ci=boot_ci(d),
                                                      p=float(wilcoxon(d, zero_method="zsplit").pvalue) if (d != 0).any() else 1.0)
        # runtime
        t = [A.load(p)["time"] for p in paths]
        res[split + "_runtime_sec_mean"] = {k: float(np.mean([x[k] for x in t])) for k in t[0]}
    R = pd.concat(allR)
    R.to_csv(os.path.join(OUT, "test_comparisons.csv"), index=False)
    json.dump(res, open(os.path.join(OUT, "test_stats.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(R.round(4).to_string())
    print(json.dumps(res, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
