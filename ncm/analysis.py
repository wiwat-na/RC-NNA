"""Offline selection rules and evaluation on cached results."""
import glob, os, pickle
import numpy as np
import pandas as pd
from .core import combined_rule

BASE_SCALES = (5, 10, 20, 40)


def load(path):
    with open(path, "rb") as f:
        res = pickle.load(f)
    obs = path[:-4] + ".obs.npz"
    if os.path.exists(obs):
        z = np.load(obs)
        res["kap_all"], res["kclean"] = z["kap_all"], z["kclean"]
    return res


def _sidx(res, scales):
    return [i for i, s in enumerate(res["scales"]) if s in scales]


def gamma_pool_v1(res, ref="uniform", R=None, scales=BASE_SCALES):
    """Return kbar (pool x C), gamma (pool x C); pool row 0 = data, rows 1..R
    = references. Each member's gamma uses the other R members as reference
    (exchangeable construction for the Monte Carlo test)."""
    si = _sidx(res, scales)
    K0 = res["kap"][:, si]
    KR = res["ref"][ref]["kap"][:R, :, si] if R else res["ref"][ref]["kap"][:, :, si]
    P = np.concatenate([K0[None], KR], 0)            # (R+1, C, S)
    kbar = np.nanmean(P, 2)
    tot = np.nansum(P, 0)
    cnt = np.sum(np.isfinite(P), 0)
    gam = np.empty(P.shape[:2])
    for j in range(P.shape[0]):
        Pj = np.where(np.isfinite(P[j]), P[j], 0)
        c = cnt - np.isfinite(P[j])
        with np.errstate(invalid="ignore", divide="ignore"):
            refmean = (tot - Pj) / c
        gam[j] = np.nanmean(P[j] - refmean, 1)
    valid = res["ok"][None, :] & np.isfinite(gam)
    gam[~valid[:1].repeat(len(gam), 0)] = np.nan   # same candidate set for all
    kbar[:, ~res["ok"]] = np.nan
    return kbar, gam


def pool_arrays(res, ref="uniform", R=None, scales=BASE_SCALES):
    """Member-level arrays for the symmetric pool (revision 2, R04/R05).
    A run of candidate c on pool member j is *successful* if the algorithm
    returned a labelling, and *valid* if that labelling has at least two
    non-noise clusters (K_jc >= 2).  The same rule is applied to every member.
    P[j, c, s]: kappa (noise points as singletons) for valid runs; 0 for
    successful runs with K_jc < 2 (one cluster, one cluster plus noise, or only
    noise; convention b = 1, kappa = 0, Eq. (1)); NaN for failed runs.
    V[j, c]: run valid.  Observed member: success from res['kap_all']
    (experiments/observed_full.py), K from res['Keff'] (non-noise clusters);
    reference members: K from res['ref'][ref]['Keff'] (for the calibration
    study written by experiments/calib_ref_keff.py)."""
    si = _sidx(res, scales)
    if not si:
        # empty scale set (n <= 5): no candidate can be scored on any member
        n_mem = 1 + (len(res["ref"][ref]["kap"][:R]) if R else len(res["ref"][ref]["kap"]))
        C = len(res["kap_all"])
        return np.zeros((n_mem, C, 0)), np.zeros((n_mem, C), bool)
    if "kap_all" not in res:
        raise ValueError("observed kappa for all candidates missing: run experiments/observed_full.py")
    rf = res["ref"][ref]
    sl = slice(None, R) if R else slice(None)
    K0 = np.asarray(res["kap_all"], float)[:, si]
    KR = np.asarray(rf["kap"][sl][:, :, si], float)
    P = np.concatenate([K0[None], KR], 0)
    kc = np.concatenate([np.asarray(res["Keff"])[None], np.asarray(rf["Keff"])[sl]], 0)
    succ = np.isfinite(P).all(2)
    V = succ & (kc >= 2)
    P = np.where(V[..., None], P, np.where(succ[..., None], 0.0, np.nan))
    return P, V


def gamma_pool(res, ref="uniform", R=None, scales=BASE_SCALES):
    """Symmetric pool (revision 2): kbar and gamma per member, each member's
    gamma using the other R members as reference (successful runs only);
    a candidate is scored on member j only if it is valid on member j and at
    least one other member has a successful run."""
    P, V = pool_arrays(res, ref, R, scales)
    fin = np.isfinite(P).all(2)                       # successful runs
    Pz = np.where(fin[..., None], P, 0.0)
    cnt = fin.sum(0)
    gam = np.full(P.shape[:2], np.nan)
    if P.shape[2] == 0:
        return gam.copy(), gam
    kbar = np.where(V, P.mean(2), np.nan)
    for j in range(P.shape[0]):
        c = cnt - fin[j]
        # sum over the other members in sorted order, so that the floating-point
        # result does not depend on the order of the pool (exact equivariance)
        tot_j = np.sort(np.delete(Pz, j, 0), axis=0).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            refmean = tot_j / c[:, None]
        g = (P[j] - refmean).mean(1)
        gam[j] = np.where(V[j] & (c > 0), g, np.nan)
    kbar = np.where(np.isfinite(gam), kbar, np.nan)
    return kbar, gam


def pool_scores(res, ref="uniform", R=None, tau=0.95, scales=BASE_SCALES):
    """T_j for every pool member (selected gamma, -inf if no valid candidate)
    and the selection on the observed member (row 0)."""
    kbar, gam = gamma_pool(res, ref, R, scales)
    T = np.full(len(gam), -np.inf)
    sel0 = -1
    for j in range(len(gam)):
        s = combined_rule(kbar[j], gam[j], tau)
        if s >= 0:
            T[j] = gam[j][s]
        if j == 0:
            sel0 = s
    return T, sel0, gam


def rank_pvalue(T):
    """Upper-rank Monte Carlo p-value, ties counted against rejection."""
    return (np.sum(T[1:] >= T[0]) + 1) / len(T)


def select_nc(res, ref="uniform", R=None, tau=0.95, alpha=0.05, scales=BASE_SCALES,
              test="both", return_parts=False):
    """Proposed rule. Returns (selected index or -1 for K=1, p-value, max gamma).
    With return_parts, also returns T0."""
    T, sel, gam = pool_scores(res, ref, R, tau, scales)
    if sel < 0:
        out = (-1, 1.0, np.nan)
        return out + (-np.inf,) if return_parts else out
    p = rank_pvalue(T)
    maxg = np.nanmax(gam[0])
    null = (test in ("both", "gap") and T[0] <= 0) or (test in ("both", "p") and p > alpha)
    out = ((-1 if null else sel), p, maxg)
    return out + (T[0],) if return_parts else out


def _argmax(v):
    v = np.asarray(v, float)
    return int(np.nanargmax(v)) if np.isfinite(v).any() else -1


def method_selections(res, R=None, alpha=0.05):
    ok = res["ok"]
    si = _sidx(res, BASE_SCALES)
    out = {}
    kbar = np.where(ok, np.nanmean(res["kap"][:, si], 1), np.nan)
    out["NC_combined"] = select_nc(res, "uniform", R, alpha=alpha)[0]
    out["NC_combined_noKtest"] = select_nc(res, "uniform", R, test="none")[0]
    for t in res["ref"]:
        if t != "uniform":
            out[f"NC_combined_{t}"] = select_nc(res, t, R, alpha=alpha)[0]
    ext = tuple(s for s in res["scales"])
    out["NC_combined_extscales"] = select_nc(res, "uniform", R, alpha=alpha, scales=ext)[0]
    _, gam = gamma_pool(res, "uniform", R)
    g0 = gam[0]
    out["abl_gamma_only"] = -1 if not np.isfinite(g0).any() or np.nanmax(g0) <= 0 else _argmax(g0)
    out["abl_kappa_multiscale"] = _argmax(kbar)
    i10 = list(res["scales"]).index(10)
    out["abl_kappa_k10"] = _argmax(np.where(ok, res["kap"][:, i10], np.nan))
    A = res["kap"][:, si] * (1 - res["E0"][:, None]) + res["E0"][:, None]
    out["abl_A_raw"] = _argmax(np.where(ok, A.mean(1), np.nan))
    out["abl_edge_ami"] = _argmax(res["eami"])
    # Akhanli & Hennig style calibration with random clusterings on the data
    if "ah" in res:
        Ks = np.array(sorted(res["ah"]))
        mu = {K: np.nanmean(res["ah"][K][:, si].mean(1)) for K in Ks}
        sd = {K: np.nanstd(res["ah"][K][:, si].mean(1)) + 1e-9 for K in Ks}
        cal = np.full(len(kbar), np.nan)
        for c in range(len(kbar)):
            if ok[c]:
                K = Ks[np.argmin(np.abs(Ks - res["Keff"][c]))]
                cal[c] = (kbar[c] - mu[K]) / sd[K]
        out["abl_AH_calibrated"] = _argmax(cal)
    out["schilling_z10"] = _argmax(res["z10"])
    b = res.get("base", {})
    for k in ("silhouette", "davies_bouldin", "calinski_harabasz", "dunn", "dunn_nn", "wcnn",
              "dbcv", "dsi", "s_dbw", "modularity"):
        if k in b:
            out[k] = _argmax(np.where(ok, b[k], np.nan))
    if "cvnn_sep" in b:
        sep, com = b["cvnn_sep"], b["cvnn_com"]
        v = sep / np.nanmax(sep) + com / np.nanmax(com)
        out["cvnn"] = _argmax(np.where(ok, -v, np.nan))
    # Gap statistic (Tibshirani et al. 2001) with the same uniform references
    rf = res["ref"]["uniform"]
    lw = rf["logW"][:R] if R else rf["logW"]
    lw1 = rf["logW1"][:R] if R else rf["logW1"]
    gap = np.nanmean(lw, 0) - res["logW"]
    sk = np.nanstd(lw, 0) * np.sqrt(1 + 1 / len(lw))
    gap = np.where(ok, gap, np.nan)
    j = _argmax(gap)
    gap1 = lw1.mean() - res["logW1"]
    out["gap_statistic"] = -1 if j < 0 or gap1 >= gap[j] - sk[j] else j
    return out


def evaluate(paths, R=None, alpha=0.05):
    rows = []
    for p in paths:
        res = load(p)
        name = os.path.basename(p)[:-4]
        parts = name.split("__")
        fam = parts[1] if parts[0] == "syn" else parts[1].split("-")[0]
        isnull = res["K_true"] == 1
        oracle = np.nanmax(res["ari"]) if not isnull else np.nan
        for m, s in method_selections(res, R, alpha).items():
            Ksel = 1 if s < 0 else int(res["Keff"][s])
            if isnull:
                a = np.nan; reg = np.nan
            else:
                a = 0.0 if s < 0 else float(res["ari"][s])
                reg = oracle - a
            rows.append(dict(dataset=name, family=fam, method=m, null=isnull, K_true=res["K_true"],
                             K_sel=Ksel, ari=a, oracle=oracle, regret=reg,
                             algo=None if s < 0 else res["specs"][s]["algo"],
                             correct_K1=(Ksel == 1) if isnull else None,
                             false_K1=(Ksel == 1) if not isnull else None))
    return pd.DataFrame(rows)


def restrict(res, algos=None, kmax=None):
    """Copy of res with candidates outside `algos` (or K > kmax) disabled."""
    r = dict(res)
    keep = np.array([(algos is None or s["algo"] in algos) and
                     (kmax is None or s.get("K", 0) <= kmax) for s in res["specs"]])
    r["ok"] = res["ok"] & keep
    r["kap"] = np.where(keep[:, None], res["kap"], np.nan)
    if "kap_all" in res:
        r["kap_all"] = np.where(keep[:, None], res["kap_all"], np.nan)
    r["ref"] = {t: dict(v, kap=np.where(keep[None, :, None], v["kap"], np.nan)) for t, v in res["ref"].items()}
    return r
