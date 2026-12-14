"""Round-4 code audit (A01): independent re-implementation of the RC-NNA scoring
map, permutation/reorder checks on every stored pool, and regeneration of
Tables 3, 4 and 7 of the manuscript directly from the raw per-member results.

The re-implementation below (`ref_*`) is written from the manuscript
(Section 3, steps 1-5) and does not call ncm.analysis: it uses explicit loops
and exactly rounded sums (math.fsum), so its result cannot depend on the order
of the pool. It is compared with the production code (ncm.analysis.select_nc)
and with the stored selections (results/*_selections.csv,
results/calibration_decisions.csv).

Usage:
  python experiments/audit_r4.py pools  [n_jobs]   # per-dataset checks -> results/audit_r4_pools.csv
  python experiments/audit_r4.py tables            # Tables 3, 4, 7 from raw -> results/audit_r4_tables.txt
Set AUDIT_RAW to read a local copy of results/raw (the network mount is slow)."""
import os, sys, glob, math, json, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed

RAW = os.environ.get("AUDIT_RAW", os.path.join(ROOT, "results", "raw"))
OUT = os.path.join(ROOT, "results")
TAU, ALPHA, S = 0.95, 0.05, (5, 10, 20, 40)
NULLS = ["uniform2", "uniform5", "gauss2", "aniso_gauss10", "t3_2"]


# ------------------------------------------------------------------ reference implementation
def ref_scores(kap, K, tau=TAU):
    """kap: (M, C, S) kappa per member/candidate/scale, NaN = failed run;
    K: (M, C) non-noise cluster counts. Returns T (M,), selected index on each
    member (-1 if none), Gamma (M, C)."""
    M, C, nS = kap.shape
    succ = [[bool(np.all(np.isfinite(kap[j, c]))) for c in range(C)] for j in range(M)]
    valid = [[succ[j][c] and K[j, c] >= 2 for c in range(C)] for j in range(M)]
    val = [[[float(kap[j, c, s]) if valid[j][c] else 0.0 for s in range(nS)] for c in range(C)]
           for j in range(M)]
    T = [-math.inf] * M; sel = [-1] * M
    G = np.full((M, C), np.nan)
    for j in range(M):
        gam, kb = {}, {}
        for c in range(C):
            if not valid[j][c] or nS == 0:
                continue
            others = [i for i in range(M) if i != j and succ[i][c]]
            if not others:
                continue
            g = [val[j][c][s] - math.fsum(val[i][c][s] for i in others) / len(others) for s in range(nS)]
            gam[c] = math.fsum(g) / nS
            kb[c] = math.fsum(val[j][c]) / nS
            G[j, c] = gam[c]
        if not gam:
            continue
        mk = max(kb.values())
        thr = mk - (1 - tau) * abs(mk)
        best = None
        for c in sorted(gam):                      # fixed candidate order, ties -> lowest index
            if kb[c] >= thr and (best is None or gam[c] > gam[best]):
                best = c
        sel[j] = best; T[j] = gam[best]
    return np.array(T), np.array(sel), G


def ref_decision(T, sel, alpha=ALPHA):
    p = (1 + sum(1 for t in T[1:] if t >= T[0])) / len(T)
    k1 = (T[0] == -math.inf) or (T[0] <= 0) or (p > alpha)
    return (-1 if k1 else int(sel[0])), (p if T[0] > -math.inf else 1.0), float(T[0])


# ------------------------------------------------------------------ pool extraction from raw files
def pool_main(path, ref="uniform", R=None):
    res = pickle.load(open(path, "rb"))
    o = np.load(path[:-4] + ".obs.npz")
    si = [i for i, s in enumerate(res["scales"]) if s in S]
    rf = res["ref"][ref]
    sl = slice(None, R) if R else slice(None)
    kap = np.concatenate([np.asarray(o["kap_all"], float)[None, :, si], np.asarray(rf["kap"][sl], float)[:, :, si]])
    K = np.concatenate([np.asarray(res["Keff"])[None], np.asarray(rf["Keff"])[sl]])
    return res, kap, K


def pool_calib(path, fix_refk=False):
    z = np.load(path); o = np.load(path[:-4] + ".obs.npz"); rk = np.load(path[:-4] + ".refk.npz")["refK"].copy()
    kap = np.concatenate([np.asarray(o["kap_all"], float)[None], z["kapR"].astype(float)])
    if fix_refk:
        # non-density candidates on calibration references: refK holds the requested K.
        # A run that returned one cluster has kappa exactly 0 at every scale -> count it as K=1.
        algo = z["algo"]; nd = ~np.isin(algo, ["dbscan", "hdbscan"])
        z0 = np.all(z["kapR"] == 0, axis=2) & nd[None, :]
        rk[z0] = 1
    K = np.concatenate([np.where(z["ok"], 2, 1)[None], rk])
    return z, kap, K


def _res_from_pool(kap, K, order):
    k, Kk = kap[order], K[order]
    return dict(n=600, scales=S, kap=np.where((Kk[0] >= 2)[:, None], k[0], np.nan), kap_all=k[0],
                ok=Kk[0] >= 2, Keff=Kk[0], ref={"uniform": dict(kap=k[1:], Keff=Kk[1:])})


def check_pool(kap, K, rng, n_perm=10):
    """Production code vs reference implementation, and production code under
    reordering of the pool. Returns dict of findings."""
    from ncm import analysis as A
    T_ref, sel_ref, G_ref = ref_scores(kap, K)
    d_ref = ref_decision(T_ref, sel_ref)
    base = _res_from_pool(kap, K, np.arange(len(kap)))
    T, sel0, gam = A.pool_scores(base)
    d_prod = A.select_nc(base, return_parts=True)
    fin = np.isfinite(T_ref)
    kb, gg = A.gamma_pool(base)
    prod_sel = np.array([A.combined_rule(kb[j], gg[j], TAU) for j in range(len(kap))])
    out = dict(
        same_finite=bool(np.array_equal(np.isfinite(T), fin) and np.array_equal(np.isfinite(gam), np.isfinite(G_ref))),
        max_abs_T=float(np.max(np.abs(T[fin] - T_ref[fin]))) if fin.any() else 0.0,
        max_abs_G=float(np.nanmax(np.abs(gam - G_ref))) if np.isfinite(G_ref).any() else 0.0,
        same_sel_all=bool(np.array_equal(prod_sel, sel_ref)),
        same_decision=bool(d_prod[0] == d_ref[0] and d_prod[1] == d_ref[1]),
        sel=int(d_prod[0]), p=float(d_prod[1]), T0=float(d_prod[3]), ref_sel=d_ref[0], ref_p=d_ref[1],
        n_minus_inf=int((~np.isfinite(T)).sum()), n_tied_T=int(len(T) - len(np.unique(T))),
        n_failed_runs=int((~np.isfinite(kap).all(2)).sum()),
        n_successful_K_lt2=int((np.isfinite(kap).all(2) & (K < 2)).sum()),
        n_tied_gamma_at_selection=int(np.sum(np.isclose(gam[0], np.nanmax(gam[0]), rtol=0, atol=0))) if np.isfinite(gam[0]).any() else 0,
    )
    eq_full, eq_refs = True, True
    for _ in range(n_perm):
        perm = rng.permutation(len(kap))           # whole pool, observed member included
        Tp, _, _ = A.pool_scores(_res_from_pool(kap, K, perm))
        eq_full &= bool(np.array_equal(Tp, T[perm]))
        pr = np.r_[0, 1 + rng.permutation(len(kap) - 1)]   # references only
        dp = A.select_nc(_res_from_pool(kap, K, pr), return_parts=True)
        eq_refs &= bool(dp[0] == d_prod[0] and dp[1] == d_prod[1] and (dp[3] == d_prod[3]))
    out.update(perm_equivariant=eq_full, refs_reorder_invariant=eq_refs)
    return out


def job(kind, path, seed):
    rng = np.random.default_rng(seed)
    try:
        if kind == "calib":
            z, kap, K = pool_calib(path)
            r = check_pool(kap, K, rng)
            _, _, K2 = pool_calib(path, fix_refk=True)
            T2, s2, _ = ref_scores(kap, K2)
            d2 = ref_decision(T2, s2)
            r.update(n_refk_K1_nondensity=int((K2 != K).sum()), sel_fixrefk=d2[0], p_fixrefk=d2[1],
                     T0_fixrefk=d2[2])
        else:
            res, kap, K = pool_main(path)
            r = check_pool(kap, K, rng)
    except Exception as e:
        return dict(kind=kind, file=os.path.basename(path), error=repr(e))
    r.update(kind=kind, file=os.path.basename(path))
    return r


def run_pools(nj):
    jobs = []
    for sp in ("test", "bench"):
        for f in sorted(glob.glob(os.path.join(RAW, sp, "*.pkl"))):
            jobs.append((sp, f))
    for f in sorted(glob.glob(os.path.join(RAW, "calib", "*__*.npz"))):
        if os.path.basename(f).count(".") == 1:
            jobs.append(("calib", f))
    rows = Parallel(n_jobs=nj, verbose=1)(delayed(job)(k, f, 4_000_000 + i) for i, (k, f) in enumerate(jobs))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "audit_r4_pools.csv"), index=False)
    # comparison with stored decisions
    lines = [f"pools checked: {len(df)}  (errors: {int(df.get('error', pd.Series(dtype=object)).notna().sum())})"]
    for k, g in df.groupby("kind"):
        lines.append(f"[{k}] n={len(g)} decision(prod)==decision(reference impl): {int(g.same_decision.sum())}/{len(g)}; "
                     f"same finite pattern: {int(g.same_finite.sum())}; same selection on every member: {int(g.same_sel_all.sum())}; "
                     f"max|T_prod-T_ref|={g.max_abs_T.max():.2e}; max|Gamma diff|={g.max_abs_G.max():.2e}; "
                     f"full-pool permutation equivariant: {int(g.perm_equivariant.sum())}/{len(g)}; "
                     f"reference reorder invariant: {int(g.refs_reorder_invariant.sum())}/{len(g)}; "
                     f"pools with failed runs: {int((g.n_failed_runs > 0).sum())}, with K<2 runs: {int((g.n_successful_K_lt2 > 0).sum())}, "
                     f"with T=-inf members: {int((g.n_minus_inf > 0).sum())}, with tied T: {int((g.n_tied_T > 0).sum())}, "
                     f"with tied max Gamma on X: {int((g.n_tied_gamma_at_selection > 1).sum())}")
    # stored decisions
    for sp in ("test", "bench"):
        st = pd.read_csv(os.path.join(OUT, f"{sp}_selections.csv"))
        st = st[st.method == "NC_combined"].set_index("dataset")
        g = df[df.kind == sp].copy(); g["dataset"] = g.file.str[:-4]
        res_k = {}
        for _, r in g.iterrows():
            res_k[r.dataset] = r.sel
        lines.append(f"[{sp}] K=1 decisions in stored selections: {int((st.K_sel == 1).sum())}; in audit: "
                     f"{int((g.sel < 0).sum())}; datasets: {len(g)}")
    cal = pd.read_csv(os.path.join(OUT, "calibration_decisions.csv"))
    cal["file"] = cal.apply(lambda r: f"{r['mode']}__{int(r.cell)}__{int(r.rep):04d}.npz", axis=1)
    g = df[df.kind == "calib"].merge(cal, on="file", how="left")
    lines.append(f"[calib] stored vs audit: reject {int((g.reject == (g.sel >= 0)).sum())}/{len(g)} equal; "
                 f"p {int(np.isclose(g.p_x, g.p_y, atol=0).sum()) if 'p_x' in g else 'n/a'}/{len(g)} equal")
    lines.append(f"[calib] non-density reference runs with kappa == 0 at all scales (one cluster returned, "
                 f"stored as K = requested): {int(g.n_refk_K1_nondensity.sum())} runs in "
                 f"{int((g.n_refk_K1_nondensity > 0).sum())} pools; decisions changed by treating them as K=1: "
                 f"{int(((g.sel >= 0) != (g.sel_fixrefk >= 0)).sum())}; p changed: {int((g.p_x != g.p_fixrefk).sum()) if 'p_x' in g else 'n/a'}")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "audit_r4_pools.txt"), "w").write(txt + "\n")
    print(txt)


# ------------------------------------------------------------------ Tables 3, 4, 7 from raw results
COMPARATORS = ["dunn_nn", "dbcv", "dunn", "wcnn", "silhouette", "cvnn", "davies_bouldin", "dsi", "gap_statistic",
               "calinski_harabasz", "s_dbw", "modularity"]


def _amax(v):
    v = np.asarray(v, float)
    return int(np.nanargmax(v)) if np.isfinite(v).any() else -1


def baseline_selections(res):
    """Independent re-coding of the baseline rules (manuscript Section 4): argmax over valid candidates of
    each score (lower-is-better scores are stored negated); CVNN normalised over the candidate set; Gap
    statistic with the global-maximum rule and the same uniform references."""
    ok = np.asarray(res["ok"]); b = res["base"]; out = {}
    for k in ("silhouette", "davies_bouldin", "calinski_harabasz", "dunn", "dunn_nn", "wcnn", "dbcv", "dsi", "s_dbw", "modularity"):
        out[k] = _amax(np.where(ok, b[k], np.nan))
    sep, com = b["cvnn_sep"], b["cvnn_com"]
    out["cvnn"] = _amax(np.where(ok, -(sep / np.nanmax(sep) + com / np.nanmax(com)), np.nan))
    rf = res["ref"]["uniform"]
    lw = np.asarray(rf["logW"], float)
    gap = np.where(ok, np.nanmean(lw, 0) - res["logW"], np.nan)
    sk = np.nanstd(lw, 0) * np.sqrt(1 + 1 / len(lw))
    j = _amax(gap)
    out["gap_statistic"] = -1 if j < 0 or (np.mean(rf["logW1"]) - res["logW1"]) >= gap[j] - sk[j] else j
    return out


def main_rows(path, rev1=False):
    res, kap, K = pool_main(path)
    T, sel, G = ref_scores(kap, K)
    d = ref_decision(T, sel)
    sels = {"NC_combined": d[0], "NC_combined_noKtest": int(sel[0]),
            "abl_gamma_only": -1 if not np.isfinite(G[0]).any() or np.nanmax(G[0]) <= 0 else _amax(G[0])}
    sels.update(baseline_selections(res))
    if rev1:
        from ncm import analysis as A, core
        kb, g = A.gamma_pool_v1(res, "uniform")
        T1 = np.full(len(g), -np.inf); s0 = -1
        for jj in range(len(g)):
            s_ = core.combined_rule(kb[jj], g[jj], TAU)
            if s_ >= 0: T1[jj] = g[jj][s_]
            if jj == 0: s0 = s_
        p1 = (np.sum(T1[1:] >= T1[0]) + 1) / len(T1)
        sels["rev1_NC_combined"] = -1 if s0 < 0 or T1[0] <= 0 or p1 > ALPHA else s0
        sels["rev1_noK"] = s0
        sels["rev1_gamma_only"] = -1 if not np.isfinite(g[0]).any() or np.nanmax(g[0]) <= 0 else _amax(g[0])
    name = os.path.basename(path)[:-4]
    null = res["K_true"] == 1
    oracle = np.nan if null else float(np.nanmax(res["ari"]))
    rows = []
    for m, s_ in sels.items():
        ari = np.nan if null else (0.0 if s_ < 0 else float(res["ari"][s_]))
        rows.append(dict(dataset=name, method=m, null=null, K1=s_ < 0, ari=ari, oracle=oracle,
                         regret=np.nan if null else oracle - ari))
    return rows


def calib_row(path):
    z, kap, K = pool_calib(path)
    T, sel, G = ref_scores(kap, K)
    d = ref_decision(T, sel)
    ok = z["ok"]; lw = z["logWR"].astype(float)
    gap = np.where(ok, np.nanmean(lw, 0) - z["logW"], np.nan)
    sk = np.nanstd(lw, 0) * np.sqrt(1 + 1 / len(lw))
    j = _amax(gap)
    gap_rej = not (j < 0 or z["logW1R"].mean() - z["logW1"] >= gap[j] - sk[j])
    # revision-1 rule (asymmetric pool) for Table 3
    from ncm import analysis as A, core
    res1 = dict(kap=np.where(ok[:, None], z["kap"].astype(float), np.nan), ok=ok, scales=S,
                ref={"uniform": dict(kap=z["kapR"].astype(float))})
    kb, g = A.gamma_pool_v1(res1, "uniform")
    T1 = np.full(len(g), -np.inf); s0 = -1
    for jj in range(len(g)):
        s_ = core.combined_rule(kb[jj], g[jj], TAU)
        if s_ >= 0: T1[jj] = g[jj][s_]
        if jj == 0: s0 = s_
    p1 = (np.sum(T1[1:] >= T1[0]) + 1) / len(T1)
    mode, cell, rep = os.path.basename(path)[:-4].split("__")
    return dict(mode=mode, cell=int(cell), rep=int(rep), reject=d[0] >= 0, p=d[1], T0=d[2], gap_reject=gap_rej,
                reject_rev1=not (s0 < 0 or T1[0] <= 0 or p1 > ALPHA))


def wilson(k, n, z=1.959963984540054):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def run_tables(nj):
    from scipy.stats import wilcoxon
    lines = []
    main = []
    for sp in ("test", "bench"):
        fs = sorted(glob.glob(os.path.join(RAW, sp, "*.pkl")))
        rr = Parallel(n_jobs=nj)(delayed(main_rows)(f, True) for f in fs)
        for r in rr:
            for x in r: x["split"] = sp
            main += r
    M = pd.DataFrame(main)
    M.to_csv(os.path.join(OUT, "audit_r4_main_rows.csv"), index=False)
    cfs = sorted(g for g in glob.glob(os.path.join(RAW, "calib", "*__*.npz")) if os.path.basename(g).count(".") == 1)
    Cc = pd.DataFrame(Parallel(n_jobs=nj)(delayed(calib_row)(f) for f in cfs))
    Cc.to_csv(os.path.join(OUT, "audit_r4_calib_rows.csv"), index=False)

    def units(sp, m):
        d = M[(M.split == sp) & (M.method == m) & (~M.null)].copy()
        d["unit"] = d.dataset.map(lambda s: "__".join(s.split("__")[:3]) if s.startswith("syn") else s)
        return d.groupby("unit")[["regret", "ari", "oracle"]].mean()

    # ---- Table 4
    T4 = {}
    for sp in ("test", "bench"):
        P = units(sp, "NC_combined")
        T4[(sp, "NC_combined")] = (P.regret.mean(), P.ari.mean(), P.oracle.mean(), None, None)
        ps, rows = [], []
        for m in COMPARATORS:
            Q = units(sp, m)
            dd = (P.regret - Q.regret).dropna()
            p2 = wilcoxon(dd, zero_method="zsplit").pvalue if (dd != 0).any() else 1.0
            rng = np.random.default_rng(0)
            bm = rng.choice(dd.values, (10000, len(dd))).mean(1)
            rows.append((m, Q.regret.mean(), Q.ari.mean(), dd.mean(), np.percentile(bm, 2.5), np.percentile(bm, 97.5)))
            ps.append(p2)
        for (m, rg, ar, md, lo, hi), ph in zip(rows, holm(ps)):
            T4[(sp, m)] = (rg, ar, md, (lo, hi), ph)
    lines.append("TABLE 4 (from raw; regret, ARI, diff [CI], Holm p)")
    for m in ["NC_combined"] + COMPARATORS:
        a, b = T4[("test", m)], T4[("bench", m)]
        if m == "NC_combined":
            lines.append(f"{m:20s} syn {a[0]:.3f} {a[1]:.3f} (oracle {a[2]:.3f}; oracle-ARI={a[2]-a[1]:.4f}) | bench {b[0]:.3f} {b[1]:.3f} (oracle {b[2]:.3f}; oracle-ARI={b[2]-b[1]:.4f})")
        else:
            lines.append(f"{m:20s} syn {a[0]:.3f} {a[1]:.3f} p={a[4]:.3f} | bench {b[0]:.3f} {b[1]:.3f} {b[2]:+.3f} [{b[3][0]:+.3f}, {b[3][1]:+.3f}] p={b[4]:.3f}")
    # ---- Table 7
    lines.append("TABLE 7 (from raw): family: fitted p<=a, reported/n, rate [CI] | known p<=a, reported/n, rate [CI] | gap %")
    for i, nm in enumerate(NULLS):
        f = Cc[(Cc["mode"] == "fitted") & (Cc.cell == i)]; k = Cc[(Cc["mode"] == "known") & (Cc.cell == i)]
        fl, fh = wilson(int(f.reject.sum()), len(f)); kl, kh = wilson(int(k.reject.sum()), len(k))
        lines.append(f"{nm:14s} {int((f.p <= ALPHA).sum())} {int(f.reject.sum())}/{len(f)} {100*f.reject.mean():.1f} [{100*fl:.1f}, {100*fh:.1f}] | "
                     f"{int((k.p <= ALPHA).sum())} {int(k.reject.sum())}/{len(k)} {100*k.reject.mean():.1f} [{100*kl:.1f}, {100*kh:.1f}] | {100*f.gap_reject.mean():.1f}")
    # ---- Table 3
    def mreg(sp, m):
        return units(sp, m).regret.mean()
    def nK1(sp, m, null):
        d = M[(M.split == sp) & (M.method == m) & (M.null == null)]
        return int(d.K1.sum()), len(d)
    lines.append("TABLE 3 (from raw): quantity: revision 1 | revision 2")
    for lab, m1, m2, sp in (("Synthetic regret, RC-NNA", "rev1_NC_combined", "NC_combined", "test"),
                            ("Benchmark regret, RC-NNA", "rev1_NC_combined", "NC_combined", "bench"),
                            ("Synthetic regret, Gamma only", "rev1_gamma_only", "abl_gamma_only", "test"),
                            ("Benchmark regret, Gamma only", "rev1_gamma_only", "abl_gamma_only", "bench"),
                            ("Benchmark regret, no K=1 decision", "rev1_noK", "NC_combined_noKtest", "bench")):
        lines.append(f"{lab}: {mreg(sp, m1):.3f} | {mreg(sp, m2):.3f}")
    lines.append(f"Null test sets with K=1: {nK1('test', 'rev1_NC_combined', True)} | {nK1('test', 'NC_combined', True)}")
    lines.append(f"Benchmark K=1 reports: {nK1('bench', 'rev1_NC_combined', False)} | {nK1('bench', 'NC_combined', False)}")
    for i, nm in enumerate(NULLS):
        f = Cc[(Cc["mode"] == "fitted") & (Cc.cell == i)]
        lines.append(f"Fitted null rejection {nm} (%): {100*f.reject_rev1.mean():.1f} | {100*f.reject.mean():.1f}")
    kn = Cc[Cc["mode"] == "known"].groupby("cell")
    lines.append(f"Known null rejection range (%): {100*kn.reject_rev1.mean().min():.1f}-{100*kn.reject_rev1.mean().max():.1f} | "
                 f"{100*kn.reject.mean().min():.1f}-{100*kn.reject.mean().max():.1f}")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import calibration as CAL
    pw = Cc[Cc["mode"] == "power"].copy()
    pw["delta"] = pw.cell.map(lambda c: CAL.POWER_GRID[c].get("delta", np.nan))
    for dl in (3.5, 5.0):
        q = pw[pw.delta == dl].groupby("cell")
        lines.append(f"Mean power delta={dl} (%): {100*q.reject_rev1.mean().mean():.0f} | {100*q.reject.mean().mean():.0f}")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "audit_r4_tables.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "pools":
        run_pools(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif sys.argv[1] == "tables":
        run_tables(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
