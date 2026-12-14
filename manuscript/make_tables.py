"""Generate all tables, numbers and revision figures of main.tex from
research/results.  Run: python make_tables.py   (from any directory)."""
import os, sys, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
# layout 1: <root>/manuscript + <root>/research (archive); layout 2: repository root = research/,
# this file in <repo>/manuscript (round 4, A02). RCNNA_RESULTS overrides both.
_RROOT = os.path.join(HERE, "..", "research") if os.path.isdir(os.path.join(HERE, "..", "research", "results")) else os.path.join(HERE, "..")
RES = os.environ.get("RCNNA_RESULTS", os.path.join(_RROOT, "results"))
sys.path.insert(0, _RROOT)
from ncm import analysis as A  # noqa

NAMES = {"NC_combined": "RC-NNA (combined rule)", "dunn_nn": "DuNN", "dbcv": "DBCV", "dunn": "Dunn",
         "wcnn": "WCNN", "silhouette": "Silhouette", "cvnn": "CVNN", "davies_bouldin": "Davies--Bouldin",
         "dsi": "DSI", "gap_statistic": "Gap statistic", "calinski_harabasz": "Calinski--Harabasz",
         "s_dbw": "S\\_Dbw", "modularity": "kNN modularity"}
macros = {}


def f3(x):
    return f"{x:.3f}"


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out


def boot_ci(d, B=10000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def write(name, s):
    open(os.path.join(HERE, name), "w").write(s.rstrip() + "\n")


# ------------------------------------------------------------------ Table 1
cmp = pd.read_csv(os.path.join(RES, "test_comparisons.csv"))
_s = {sp: pd.read_csv(os.path.join(RES, f"{sp}_selections.csv")) for sp in ("test", "bench")}
ari = {sp: {"ari": _s[sp][~_s[sp].null].groupby("method").ari.mean().to_dict(),
            "oracle": float(_s[sp][~_s[sp].null].drop_duplicates("dataset").oracle.mean())} for sp in _s}
json.dump(ari, open(os.path.join(RES, "selected_ari_summary.json"), "w"), indent=1)
rows = []
t = cmp[cmp.set == "test"].set_index("comparator"); b = cmp[cmp.set == "bench"].set_index("comparator")
order = list(t.sort_values("mean_regret_comp").index)
nc_t, nc_b = t.mean_regret_NC.iloc[0], b.mean_regret_NC.iloc[0]
rows.append(f"RC-NNA (combined rule) & {f3(nc_t)} & {f3(ari['test']['ari']['NC_combined'])} & -- & "
            f"{f3(nc_b)} & {f3(ari['bench']['ari']['NC_combined'])} & -- & -- \\\\")
for c in order:
    if c not in NAMES:
        continue
    rt, rb = t.loc[c], b.loc[c]
    rows.append(f"{NAMES[c]} & {f3(rt.mean_regret_comp)} & {f3(ari['test']['ari'][c])} & {fp(rt.p_holm_comparators)} & "
                f"{f3(rb.mean_regret_comp)} & {f3(ari['bench']['ari'][c])} & "
                f"${rb.mean_diff:+.3f}$ [${rb.ci_lo:+.3f}$, ${rb.ci_hi:+.3f}$] & {fp(rb.p_holm_comparators)} \\\\")
write("tab_main.tex", r"""\begin{table}[t]
\centering\footnotesize
\caption{Mean selection regret (lower is better) and mean ARI of the selected partition. Synthetic: 35 structured configurations of the test set (245 data sets, averaged over seeds); benchmark: 49 data sets. Oracle ARI: """ + f"{ari['test']['oracle']:.3f} (synthetic), {ari['bench']['oracle']:.3f} (benchmark)" + r""". Regret is oracle ARI minus selected ARI per data set; regret, ARI and oracle are rounded separately from unrounded means, so they may disagree by 0.001. Differences are RC-NNA minus baseline with bootstrap 95\% CI; $p$ values are Holm-adjusted two-sided Wilcoxon tests over the twelve baselines.}
\label{tab:main}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}
\toprule
& \multicolumn{3}{c}{Synthetic test} & \multicolumn{4}{c}{Benchmark} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
Method & Regret & ARI & Holm $p$ & Regret & ARI & Difference [95\% CI] & Holm $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")


# ------------------------------------------------------------ Figure regret
fr = [("RC-NNA", nc_t, nc_b)] + [(NAMES[c].replace("\\_", "_").replace("--", "–"), t.loc[c].mean_regret_comp,
                                   b.loc[c].mean_regret_comp) for c in order if c in NAMES]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for i, (nm, a, bb) in enumerate(fr):
    c = "#1f6fd1" if i == 0 else "0.55"
    ax.plot([a, bb], [i, i], color=c, alpha=0.45, lw=2)
    ax.scatter(a, i, color=c, marker="o", s=34, zorder=3, label="Synthetic test (35 configurations)" if i == 1 else None)
    ax.scatter(bb, i, color=c, marker="s", s=34, zorder=3, label="Benchmark (49 data sets)" if i == 1 else None)
ax.set_yticks(range(len(fr))); ax.set_yticklabels([f[0] for f in fr]); ax.invert_yaxis()
ax.set_xlabel("Mean selection regret (lower is better)"); ax.grid(axis="x", color="0.9")
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2, frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "fig_regret.png"), dpi=200)

# ------------------------------------------- family and ablation tables (from selections)
sel = {sp: pd.read_csv(os.path.join(RES, f"{sp}_selections.csv")) for sp in ("test", "bench")}
st = sel["test"][~sel["test"].null]; sb = sel["bench"]
FAM = [("blobs", "Blobs"), ("unequal_blobs", "Unequal"), ("density", "Density"), ("highdim", "High-dim"),
       ("bridges", "Bridges"), ("circles", "Circles"), ("moons", "Moons")]
fam = st.pivot_table(index="method", columns="family", values="regret", aggfunc="mean")
frows = []
for m in ["NC_combined", "dunn_nn", "dbcv", "silhouette", "cvnn", "gap_statistic"]:
    nm = "RC-NNA (combined rule)" if m == "NC_combined" else NAMES[m]
    frows.append(nm + " & " + " & ".join(f3(fam.loc[m, k]) for k, _ in FAM) + " \\\\")
write("tab_family.tex", r"""\begin{table}[t]
\centering\small
\caption{Mean regret by synthetic family (test seeds 3--9; five configurations per family).}
\label{tab:family}
\begin{tabular}{lccccccc}
\toprule
Method & """ + " & ".join(n for _, n in FAM) + r""" \\
\midrule
""" + "\n".join(frows) + r"""
\bottomrule
\end{tabular}
\end{table}""")
ABL = [("NC_combined", "RC-NNA (proposed)"), ("NC_combined_noKtest", "Combined rule, no $K=1$ test"),
       ("abl_gamma_only", "$\\Gamma$ only"), ("abl_kappa_multiscale", "$\\bar\\kappa$ only (multiscale)"),
       ("abl_kappa_k10", "$\\kappa_{10}$ only"), ("abl_edge_ami", "edge-AMI ($k=10$)"),
       ("abl_A_raw", "Raw agreement $A$"), ("abl_AH_calibrated", "Random-clustering calibration (A\\&H)"),
       ("NC_combined_gaussian", "Gaussian reference"), ("NC_combined_idmatch", "ID-matched reference")]
reg_t = st.groupby("method").regret.mean(); reg_b = sb.groupby("method").regret.mean()
fk_t = st.groupby("method").false_K1.mean(); fk_b = sb.groupby("method").false_K1.mean()
arows = [f"{nm} & {f3(reg_t[m])} & {f3(reg_b[m])} & {f3(fk_t[m])} & {f3(fk_b[m])} \\\\" for m, nm in ABL]
write("tab_ablation.tex", r"""\begin{table}[t]
\centering\small
\caption{Ablations: mean regret on structured data and rate of $K=1$ reports on structured data (synthetic: 245 data sets; benchmark: 49 labelled data sets).}
\label{tab:ablation}
\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{Regret} & \multicolumn{2}{c}{$K=1$ report rate} \\
Variant & Synthetic & Benchmark & Synthetic & Benchmark \\
\midrule
""" + "\n".join(arows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ------------------------------------- audit, common support (R13), matched noise (R14)
cov = pd.read_csv(os.path.join(RES, "baseline_coverage_audit.csv"), header=[0, 1], index_col=0)
cs = pd.read_csv(os.path.join(RES, "common_support_summary.csv"))
covname = {"dunn_nn": "DuNN", "wcnn": "WCNN", "dbcv": "DBCV", "silhouette": "Silhouette", "dunn": "Dunn",
           "davies_bouldin": "Davies--Bouldin", "calinski_harabasz": "Calinski--Harabasz", "dsi": "DSI",
           "s_dbw": "S\\_Dbw", "modularity": "kNN modularity", "cvnn": "CVNN", "gap_statistic": "Gap statistic"}
crow = []
def csr(sp, c, var="sel"):
    return cs[(cs.split == sp) & (cs.baseline == c) & (cs.rcnna == var)].iloc[0]
for k, nm in covname.items():
    c = k
    t_, b_ = csr("test", c), csr("bench", c)
    crow.append(f"{nm} & {cov.loc[k, ('cov', 'test')]:.2f} & {cov.loc[k, ('cov_density', 'test')]:.2f} & "
                f"{cov.loc[k, ('cov', 'bench')]:.2f} & {f3(t_.regret_base)} & {f3(t_.regret_nc)} & {fp(t_.p_holm)} & "
                f"{f3(b_.regret_base)} & {f3(b_.regret_nc)} & {fp(b_.p_holm)} \\\\")
write("tab_audit.tex", r"""\begin{table}[t]
\centering\footnotesize
\caption{Baseline audit and pairwise common-support comparison. Coverage: fraction of the valid candidates of a data set (at least two non-noise clusters) to which the baseline assigns a finite score under the primary protocol (noise as singletons), averaged over the 245 structured synthetic or 49 benchmark data sets; ``dens.'' restricts this to the 8 density-based candidates. Common support: for each data set and baseline, only the valid candidates that both the baseline and RC-NNA can score (as a fraction of the valid candidates this equals the coverage, because RC-NNA scores every valid candidate); the oracle is recomputed on this set, and RC-NNA uses the combined rule without the $K=1$ decision (selection only) on the same set. No support was empty. For the Gap statistic the score is the gap of each candidate and the selection is its maximum (no $K=1$ rule). Regret is averaged over 35 synthetic configurations or 49 benchmark data sets; Holm-adjusted two-sided Wilcoxon $p$ over the twelve baselines (the family fixed in the analysis script before the results were computed). Results with the $K=1$ decision are in the supplementary file \texttt{common\_support\_summary.csv}.}
\label{tab:audit}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lccccccccc}
\toprule
& \multicolumn{3}{c}{Coverage (primary)} & \multicolumn{3}{c}{Common support, synthetic} & \multicolumn{3}{c}{Common support, benchmark} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Baseline & Syn. & Syn. dens. & Bench. & Baseline & RC-NNA & Holm $p$ & Baseline & RC-NNA & Holm $p$ \\
\midrule
""" + "\n".join(crow) + r"""
\bottomrule
\end{tabular}
\end{table}""")
macros["covDunnTest"] = f"{100 * cov.loc['dunn_nn', ('cov', 'test')]:.0f}\\%"
macros["covWcnnTest"] = f"{100 * cov.loc['wcnn', ('cov', 'test')]:.0f}\\%"
d_t, d_b = csr("test", "dunn_nn"), csr("bench", "dunn_nn")
nsig_cs_t = int(((cs.split == "test") & (cs.rcnna == "sel") & (cs.p_holm < 0.05)).sum())
nsig_cs_b = int(((cs.split == "bench") & (cs.rcnna == "sel") & (cs.p_holm < 0.05)).sum())
nsig_csf_b = int(((cs.split == "bench") & (cs.rcnna == "full") & (cs.p_holm < 0.05)).sum())
macros["csText"] = (
    f"On common support (Table~\\ref{{tab:audit}}), RC-NNA remained significantly better than {nsig_cs_t} of the twelve "
    f"baselines on synthetic data, but not than DuNN: restricted to the {100 * cov.loc['dunn_nn', ('common', 'test')]:.0f}\\% of valid candidates that DuNN can "
    f"score, mostly centroid, linkage and spectral partitions, DuNN had regret {f3(d_t.regret_base)} and RC-NNA "
    f"{f3(d_t.regret_nc)} (difference ${d_t.mean_diff:+.3f}$, 95\\% CI $[{d_t.ci_lo:+.3f},{d_t.ci_hi:+.3f}]$, Holm $p={d_t.p_holm:.2f}$). "
    f"On the partitions both can score, the two indices therefore ranked candidates about equally well; the synthetic "
    f"advantage over DuNN in Table~\\ref{{tab:main}} arises on data sets where a density-based candidate is the best one "
    f"(Table~\\ref{{tab:noise}} shows that DuNN still did worse when it could score those partitions after noise "
    f"reassignment). On the benchmark, selection-only RC-NNA was significantly better than {nsig_cs_b} of the "
    f"twelve baselines on common support ({nsig_csf_b} with the $K=1$ decision), again not including DuNN "
    f"(${d_b.mean_diff:+.3f}$, $[{d_b.ci_lo:+.3f},{d_b.ci_hi:+.3f}]$).")
mn_path = os.path.join(RES, "matched_noise_summary.csv")
if os.path.exists(mn_path):
    mn = pd.read_csv(mn_path)
    nrow = []
    for c in ["dunn_nn", "wcnn", "dbcv", "silhouette", "cvnn", "dunn", "davies_bouldin", "calinski_harabasz",
              "dsi", "s_dbw", "modularity", "gap_statistic"]:
        cells = []
        for prot in ("S_singleton", "A_reassigned"):
            for sp in ("test", "bench"):
                r_ = mn[(mn.split == sp) & (mn.protocol == prot) & (mn.comparator == c)].iloc[0]
                cells.append(f"{f3(r_.regret_comp)} ({fp(r_.p_holm)})")
        nrow.append(NAMES[c] + " & " + " & ".join(cells) + " \\\\")
    ncr = []
    for prot in ("S_singleton", "A_reassigned"):
        for sp in ("test", "bench"):
            r_ = mn[(mn.split == sp) & (mn.protocol == prot)].iloc[0]
            ncr.append(f"{f3(r_.regret_rcnna)}")
    orc = []
    for prot in ("S_singleton", "A_reassigned"):
        for sp in ("test", "bench"):
            orc.append(f3(mn[(mn.split == sp) & (mn.protocol == prot)].iloc[0].oracle_ari))
    write("tab_noise.tex", r"""\begin{table}[t]
\centering\footnotesize
\caption{Matched noise-handling sensitivity. Every method, RC-NNA included, evaluates the same partition versions within a protocol, and the oracle is taken within that protocol. S: noise points are singleton clusters (primary). A: each noise point joins the cluster of its nearest non-noise point; for RC-NNA the same reassignment is applied on every reference member. Entries: mean regret (Holm-adjusted two-sided Wilcoxon $p$ of RC-NNA versus the baseline). Synthetic: 35 configurations; benchmark: 49 data sets.}
\label{tab:noise}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{Protocol S (singletons)} & \multicolumn{2}{c}{Protocol A (reassigned)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Method & Synthetic & Benchmark & Synthetic & Benchmark \\
\midrule
Oracle ARI & """ + " & ".join(orc) + r""" \\
RC-NNA & """ + " & ".join(ncr) + r""" \\
""" + "\n".join(nrow) + r"""
\bottomrule
\end{tabular}
\end{table}""")
    g_ = lambda sp, prot, c: mn[(mn.split == sp) & (mn.protocol == prot) & (mn.comparator == c)].iloc[0]
    a_t, a_b = g_("test", "A_reassigned", "dunn_nn"), g_("bench", "A_reassigned", "dunn_nn")
    nsA_t = int(((mn.split == "test") & (mn.protocol == "A_reassigned") & (mn.p_holm < 0.05)).sum())
    nsA_b = int(((mn.split == "bench") & (mn.protocol == "A_reassigned") & (mn.p_holm < 0.05)).sum())
    macros["sensText"] = (
        f"Table~\\ref{{tab:noise}} repeats the comparison with every method evaluating the same partition versions. Under "
        f"protocol A, in which noise points are reassigned for all methods and the oracle is recomputed, RC-NNA had regret "
        f"{f3(a_t.regret_rcnna)} (synthetic) and {f3(a_b.regret_rcnna)} (benchmark); DuNN, which can now score the density-based "
        f"partitions, had {f3(a_t.regret_comp)} and {f3(a_b.regret_comp)} (Holm-adjusted $p$ {fp(a_t.p_holm)} and {fp(a_b.p_holm)}). RC-NNA was "
        f"significantly better than {nsA_t} of twelve baselines on synthetic data and {nsA_b} on the benchmark under protocol A. "
        f"Under protocol A RC-NNA reported $K=1$ for {int(a_b.K1_rcnna)} of the 49 benchmark data sets (protocol S: "
        f"{int(g_('bench', 'S_singleton', 'dunn_nn').K1_rcnna)}), and without the $K=1$ decision its benchmark regret was "
        f"{f3(g_('bench', 'A_reassigned', 'NC_combined_noKtest').regret_comp)}. "
        "The primary analysis is unchanged; this is a secondary analysis.")
else:
    macros["sensText"] = "[matched noise analysis pending]"
    write("tab_noise.tex", "")

# ------------------------------------------------------- numbers quoted in the text (R2)
stj = json.load(open(os.path.join(RES, "test_stats.json")))
macros["synReg"], macros["benchReg"] = f3(nc_t), f3(nc_b)
macros["synARI"], macros["benchARI"] = f3(ari["test"]["ari"]["NC_combined"]), f3(ari["bench"]["ari"]["NC_combined"])
macros["synOracle"], macros["benchOracle"] = f3(ari["test"]["oracle"]), f3(ari["bench"]["oracle"])
for sp, key in (("test", "syn"), ("bench", "bench")):
    macros[key + "Rank"] = f"{stj[sp]['mean_ranks']['NC_combined']:.2f}"
    macros[key + "FriedChi"] = f"{stj[sp]['friedman_chi2']:.1f}"
    fpv_ = stj[sp]["friedman_p"]
    macros[key + "FriedP"] = (f"p<10^{{{int(np.floor(np.log10(fpv_))) + 1}}}" if fpv_ < 1e-4 else f"p={fpv_:.3f}")
macros["synMaxHolm"] = f"{t.loc[[c for c in t.index if c in NAMES and c != 'NC_combined'], 'p_holm_comparators'].max():.3f}"
for c, k in (("dunn_nn", "Dunn"), ("dbcv", "Dbcv")):
    macros["syn" + k] = f3(t.loc[c].mean_regret_comp); macros["bench" + k] = f3(b.loc[c].mean_regret_comp)
    macros["bench" + k + "Diff"] = f"${b.loc[c].mean_diff:+.3f}$, 95\\% CI $[{b.loc[c].ci_lo:+.3f},{b.loc[c].ci_hi:+.3f}]$"
sig_b = [NAMES[c] for c in b.index if c in NAMES and c != "NC_combined" and b.loc[c].p_holm_comparators < 0.05]
macros["benchSigList"] = ", ".join(sig_b[:-1]) + " and " + sig_b[-1] if len(sig_b) > 1 else (sig_b[0] if sig_b else "none")
nul = sel["test"][sel["test"].null]
NULLCFG = {"0": "uniform 2-D", "1": "uniform 5-D", "2": "Gaussian 2-D", "3": "anisotropic Gaussian 10-D", "4": "Student-$t_3$ 2-D"}
def nrej(m):
    x = nul[(nul.method == m) & (nul.K_sel > 1)]
    return len(x), x.dataset.str.split("__").str[2].map(NULLCFG).value_counts()
k0, v0 = nrej("NC_combined"); lo0, hi0 = wilson(k0, 35)
macros["nullKone"] = str(35 - k0); macros["nullRej"] = str(k0)
macros["nullRejPct"] = f"{100 * k0 / 35:.1f}\\%, Wilson 95\\% CI {100 * lo0:.1f}--{100 * hi0:.1f}\\%"
macros["nullRejWhich"] = " and ".join(f"{n_} {k_}" for k_, n_ in v0.items()) + (" data set" if k0 == 1 else " data sets")
ki, _ = nrej("NC_combined_idmatch"); kg, vg = nrej("NC_combined_gaussian"); kgap, _ = nrej("gap_statistic")
macros["nullIdRej"] = str(ki); macros["nullGaussRej"] = str(kg)
macros["nullGaussWhich"] = ", ".join(f"{n_} {k_}" for k_, n_ in vg.items())
macros["nullGapKone"] = str(35 - kgap)
bk = sb[(sb.method == "NC_combined") & (sb.K_sel == 1)].dataset.str.replace("bench__", "").str.replace("fcps-", "").str.replace("-", "/")
macros["benchKone"] = str(len(bk)); macros["benchKoneList"] = ", ".join(bk[:-1]) + " and " + bk.iloc[-1]
macros["benchKoneId"] = str(int(((sb.method == "NC_combined_idmatch") & (sb.K_sel == 1)).sum()))
macros["synKone"] = str(int(((st.method == "NC_combined") & (st.K_sel == 1)).sum()))
macros["benchNoK"] = f3(reg_b["NC_combined_noKtest"]); macros["synNoK"] = f3(reg_t["NC_combined_noKtest"])
macros["benchGam"] = f3(reg_b["abl_gamma_only"]); macros["synGam"] = f3(reg_t["abl_gamma_only"])
macros["synKbar"] = f3(reg_t["abl_kappa_multiscale"]); macros["synAH"] = f3(reg_t["abl_AH_calibrated"])
macros["benchKbar"] = f3(reg_b["abl_kappa_multiscale"])
macros["synAHp"] = fp(t.loc["abl_AH_calibrated"].p_two_sided).replace("$<$", "<")
h2 = stj["H2_unequal_kappa_minus_Araw"]
macros["hTwo"] = f"${h2['mean']:+.3f}$ (95\\% CI $[{h2['ci'][0]:+.3f},{h2['ci'][1]:+.3f}]$)"
macros["hThreeSyn"] = (f"${t.loc['abl_kappa_multiscale'].mean_diff:+.3f}$, $p={t.loc['abl_kappa_multiscale'].p_two_sided:.3f}$, and "
                       f"${t.loc['abl_gamma_only'].mean_diff:+.3f}$, $p={t.loc['abl_gamma_only'].p_two_sided:.3f}$")
macros["hThreeBench"] = f"{f3(reg_b['abl_gamma_only'])} vs.\\ {f3(nc_b)}, $p={b.loc['abl_gamma_only'].p_two_sided:.2f}$"
macros["hThreeSupported"] = ("was supported on synthetic data" if max(t.loc['abl_kappa_multiscale'].p_two_sided, t.loc['abl_gamma_only'].p_two_sided) < 0.05
                             else "was only partly supported on synthetic data")
moon = fam.loc["NC_combined", "moons"]
macros["synMoons"] = f3(moon)

# ------------------------------------------------------- calibration + power
NULLS = ["uniform2", "uniform5", "gauss2", "aniso_gauss10", "t3_2"]
NULLNAME = {"uniform2": "Uniform 2-D", "uniform5": "Uniform 5-D", "gauss2": "Gaussian 2-D",
            "aniso_gauss10": "Anisotropic Gaussian 10-D", "t3_2": "Student-$t_3$ 2-D"}
calib_dir = os.path.join(RES, "raw", "calib")
design = json.load(open(os.path.join(RES, "calibration_design.json")))


def decide(f):
    z = np.load(f)
    o = np.load(f[:-4] + ".obs.npz")
    rk = np.load(f[:-4] + ".refk.npz")["refK"]      # non-noise clusters per reference run (R2)
    res = dict(kap=z["kap"].astype(float), kap_all=o["kap_all"], kclean=o["kclean"], ok=z["ok"],
               Keff=np.where(z["ok"], 2, 1), n=600, scales=(5, 10, 20, 40),
               ref={"uniform": dict(kap=z["kapR"].astype(float), Keff=rk)})
    sel, p, _, T0 = A.select_nc(res, "uniform", return_parts=True)
    # Gap statistic decision, same rule as in the main analysis
    ok = z["ok"]; lw = z["logWR"].astype(float)
    gap = np.where(ok, np.nanmean(lw, 0) - z["logW"], np.nan)
    sk = np.nanstd(lw, 0) * np.sqrt(1 + 1 / len(lw))
    j = int(np.nanargmax(gap)) if np.isfinite(gap).any() else -1
    g1 = z["logW1R"].mean() - z["logW1"]
    gap_rej = not (j < 0 or g1 >= gap[j] - sk[j])
    return sel >= 0, p, gap_rej, T0


rec = []
_cal_csv = os.path.join(RES, "calibration_decisions.csv")
_reuse = "--calib" not in sys.argv and os.path.exists(_cal_csv) and "T0" in open(_cal_csv).readline()
_files = [] if _reuse else sorted(g for g in glob.glob(os.path.join(calib_dir, "*__*.npz")) if os.path.basename(g).count(".") == 1)
if _reuse:
    print("reusing results/calibration_decisions.csv (run with --calib to recompute from raw files)")
for f in _files:
    mode, cell, rep = os.path.basename(f)[:-4].split("__")
    try:
        rj, p, gr, T0 = decide(f)
    except Exception as e:
        print("skip", f, e); continue
    rec.append(dict(mode=mode, cell=int(cell), rep=int(rep), reject=rj, p=p, T0=T0,
                    p_le_alpha=p <= 0.05, gap_reject=gr))
cal = pd.read_csv(_cal_csv) if _reuse else pd.DataFrame(rec)
if not _reuse:
    cal.to_csv(_cal_csv, index=False)
crow, fit_rates, known_rates = [], [], []
for ci, nm in enumerate(NULLS):
    def stat(mode):
        d = cal[(cal["mode"] == mode) & (cal.cell == ci)] if len(cal) else pd.DataFrame()
        n = len(d)
        if not n:
            return None
        kp = int(d.p_le_alpha.sum()); k = int(d.reject.sum()); lo, hi = wilson(k, n)
        return dict(n=n, kp=kp, k=k, lo=lo, hi=hi, gap=d.gap_reject.mean())
    F, Kn = stat("fitted"), stat("known")
    if F: fit_rates.append(F["k"] / F["n"])
    if Kn: known_rates.append(Kn["k"] / Kn["n"])
    cell = lambda S: (f"{S['kp']} & {S['k']}/{S['n']} & {100 * S['k'] / S['n']:.1f} [{100 * S['lo']:.1f}, {100 * S['hi']:.1f}]"
                      if S else "-- & -- & pending")
    crow.append(f"{NULLNAME[nm]} & {cell(F)} & {cell(Kn)} & {(f'{100 * F[chr(103)+chr(97)+chr(112)]:.1f}' if F else '--')} \\\\")
write("tab_calib.tex", r"""\begin{table}[t]
\centering\footnotesize
\caption{Reference-null decisions on null data ($n=600$, $\alpha=0.05$, $R=50$). $p\le\alpha$: number of data sets whose rank $p$-value was at most $\alpha$; with $R=50$ and no ties this event has probability $2/51\approx3.9\%$ under exchangeability. Reported: number with $p\le\alpha$ \emph{and} $T_0>0$, i.e.\ structure reported; rate in \% with Wilson 95\% interval. Fitted: frozen procedure with the uniform principal-component box fitted to the data; for the Gaussian and $t_3$ families this reference model is misspecified, so the fitted columns report empirical rejection rates, not type I error rates. Known: references drawn from the true generating distribution and preprocessed like the data, so the pool is exchangeable and Theorem~\ref{thm:mc} applies. Last column: rate at which the Gap statistic, with the same fitted references, chose more than one cluster.}
\label{tab:calib}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}
\toprule
& \multicolumn{3}{c}{Fitted reference} & \multicolumn{3}{c}{Known reference} & Gap \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Null family & $p\le\alpha$ & Reported & Rate [95\% CI] & $p\le\alpha$ & Reported & Rate [95\% CI] & (\%) \\
\midrule
""" + "\n".join(crow) + r"""
\bottomrule
\end{tabular}
\end{table}""")
nfit = int((cal["mode"] == "fitted").sum()) if len(cal) else 0
nkn = int((cal["mode"] == "known").sum()) if len(cal) else 0
macros["calNtotal"] = f"{nfit + nkn:,}".replace(",", "{,}")
rng_txt = lambda r: (f"{100 * min(r):.1f}--{100 * max(r):.1f}\\%" if r else "[pending]")
macros["calKnownRange"] = rng_txt(known_rates)
macros["calFitRange"] = rng_txt(fit_rates)
if nfit:
    fr = {nm: cal[(cal["mode"] == "fitted") & (cal.cell == i)].reject.mean() for i, nm in enumerate(NULLS)}
    kr = {nm: cal[(cal["mode"] == "known") & (cal.cell == i)].reject.mean() for i, nm in enumerate(NULLS)} if nkn else {}
    fpv = cal[cal["mode"] == "fitted"]
    hi75 = {nm: (fpv[fpv.cell == i].p > 0.75).mean() for i, nm in enumerate(NULLS)}
    gapr = {nm: fpv[fpv.cell == i].gap_reject.mean() for i, nm in enumerate(NULLS)}
    lo_ci, hi_ci = wilson(int(round(fr['aniso_gauss10'] * 500)), 500)
    over = [NULLNAME[nm] for i, nm in enumerate(NULLS)
            if wilson(int(fpv[fpv.cell == i].reject.sum()), int((fpv.cell == i).sum()))[0] > 0.05]
    exceed_txt = ("No family exceeded $\\alpha$ by more than Monte Carlo error." if not over else
                  "The rate exceeded $\\alpha$ beyond Monte Carlo error for " + ", ".join(over) +
                  ": the fitted uniform reference is misspecified there, and Theorem~\\ref{thm:mc} gives no guarantee.")
    known_txt = ("With references drawn from the true distribution (exchangeable pool), rejection rates were "
                 + macros["calKnownRange"] + " across families, consistent with Theorem~\\ref{thm:mc}; the conservativeness reported below for Gaussian and $t_3$ data therefore comes from the misspecified uniform reference, not from the rank test. ") if nkn else ""
    macros["calText"] = (
        f"Table~\\ref{{tab:calib}} reports {nfit:,} fitted-null and {nkn:,} known-null data sets. ".replace(",", "{,}") + known_txt +
        f"With the fitted uniform box, rejection rates ranged from {100 * min(fr.values()):.1f}\\% to {100 * max(fr.values()):.1f}\\%: "
        f"{100 * fr['uniform2']:.1f}\\% and {100 * fr['uniform5']:.1f}\\% for uniform data, where the reference model is correct "
        f"up to estimation of the box, and {100 * fr['gauss2']:.1f}\\%, {100 * fr['t3_2']:.1f}\\% and {100 * fr['aniso_gauss10']:.1f}\\% "
        f"(Wilson 95\\% CI {100 * lo_ci:.1f}--{100 * hi_ci:.1f}\\%) for the Gaussian 2-D, Student-$t_3$ and anisotropic Gaussian 10-D "
        "families, where it is misspecified; for these three families the figures are empirical rejection rates under a misspecified reference model, not type I error rates of an exact test. " + exceed_txt + " The $p$-values were "
        "not uniform (Figure~\\ref{fig:power}, right): for Gaussian 2-D and $t_3$ data "
        f"{100 * hi75['gauss2']:.0f}\\% and {100 * hi75['t3_2']:.0f}\\% of $p$-values exceeded 0.75, so the procedure was strongly "
        "conservative there, which costs power against structure embedded in such backgrounds. For comparison, the Gap statistic "
        f"with the same references chose more than one cluster in {100 * min(gapr.values()):.0f}--{100 * max(gapr.values()):.0f}\\% "
        "of these null data sets. The decision should therefore be read as a comparison with the stated reference model, "
        "not as an exact test of unimodality.")
else:
    macros["calText"] = "[Results of the additional calibration study pending.]"

PG = design["power_grid"]
pw = cal[cal["mode"] == "power"] if len(cal) else pd.DataFrame()
if len(pw):
    pr = []
    for ci, cfg in enumerate(PG):
        d = pw[pw.cell == ci]
        if len(d):
            pr.append(dict(cfg, cell=ci, n=len(d), power=d.reject.mean(), gap_power=d.gap_reject.mean(),
                           lo=wilson(d.reject.sum(), len(d))[0], hi=wilson(d.reject.sum(), len(d))[1]))
    pr = pd.DataFrame(pr); pr.to_csv(os.path.join(RES, "power_summary.csv"), index=False)
    m = pr[pr.kind == "mix2"]
    def pwr(**kw):
        s = m
        for k, v in kw.items():
            s = s[s[k] == v]
        return s.power.mean()
    sh = pr[pr.kind != "mix2"]
    d5 = m[m.delta == 5.0].power; d35 = m[m.delta == 3.5].power
    m5 = m[m.delta == 5.0].sort_values("power").iloc[0]
    macros["powerText"] = (
        "Power depended mainly on the separation of the two Gaussian components: averaged over the other factors, the "
        f"rejection rate was {100 * pwr(delta=1.5):.0f}\\%, {100 * pwr(delta=2.5):.0f}\\%, {100 * pwr(delta=3.5):.0f}\\% and "
        f"{100 * pwr(delta=5.0):.0f}\\% at $\\delta=1.5$, 2.5, 3.5 and 5 (Figure~\\ref{{fig:power}}, left). A balanced mixture of two "
        f"Gaussians with equal variance and no background noise is bimodal for $\\delta>2$, yet at $\\delta=3.5$ power was at most {100 * d35.max():.0f}\\% in every cell. This is the same "
        "conservativeness seen on Gaussian null data, and it matches the $K=1$ report on engytime, two "
        f"overlapping Gaussians. At $\\delta=5$ power was {100 * d5.min():.0f}--{100 * d5.max():.0f}\\%, lowest for $d={int(m5.d)}$, "
        f"weights {m5.w:g}/{1 - m5.w:g} and {100 * m5.bg:.0f}\\% background noise. Dimension, imbalance and background noise mattered less than separation "
        f"(power {100 * pwr(d=2):.0f}\\% vs.\\ {100 * pwr(d=10):.0f}\\% for $d=2$ vs.\\ 10; {100 * pwr(w=0.5):.0f}\\% vs.\\ "
        f"{100 * pwr(w=0.2):.0f}\\% for balanced vs.\\ 20/80 weights). For moons and circles power was "
        f"{100 * sh.power.min():.0f}--{100 * sh.power.max():.0f}\\%. The Gap statistic reported structure in "
        f"{100 * m.gap_power.mean():.0f}\\% of the mixture data sets, but because it did so on "
        f"{100 * min(gapr.values()):.0f}--{100 * max(gapr.values()):.0f}\\% of the null data sets "
        "its rate is not a usable measure of power. The full table is in the supplementary material. RC-NNA should therefore "
        "be expected to miss weakly separated Gaussian clusters; its $K=1$ decision is useful mainly to avoid reporting "
        "structure that the same algorithms also find in reference data.")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    cols = {(2, 0.5): "#1f5f9e", (2, 0.2): "#7fb1e0", (10, 0.5): "#b5452a", (10, 0.2): "#e8a07f"}
    for (d_, w_), c in cols.items():
        for bg, ls in ((0.0, "-"), (0.1, "--")):
            s = m[(m.d == d_) & (m.w == w_) & (m.bg == bg)].sort_values("delta")
            if len(s):
                ax[0].errorbar(s.delta, s.power, yerr=[s.power - s.lo, s.hi - s.power], color=c, ls=ls, lw=1.6,
                               marker="o", ms=4, capsize=2,
                               label=f"d={d_}, w={w_}" + (", 10% noise" if bg else ""))
    ax[0].axhline(0.05, color="0.5", lw=0.8, ls=":")
    ax[0].set_xlabel("mean separation $\\delta$ (component SD)"); ax[0].set_ylabel("rejection rate")
    ax[0].set_ylim(-0.02, 1.02); ax[0].legend(fontsize=6.5, ncol=2, frameon=False)
    for s in ("top", "right"):
        ax[0].spines[s].set_visible(False); ax[1].spines[s].set_visible(False)
    bins = np.linspace(0, 1, 11)
    fpv = cal[cal["mode"] == "fitted"]
    for i, nm in enumerate(NULLS):
        v = fpv[fpv.cell == i].p
        if len(v):
            h, _ = np.histogram(v, bins); ax[1].plot((bins[:-1] + bins[1:]) / 2, h / len(v) * 10, marker="o", ms=3,
                                                      lw=1.4, label=NULLNAME[nm].replace("$t_3$", "t3").replace("$", ""))
    ax[1].axhline(1, color="0.5", lw=0.8, ls=":")
    ax[1].set_xlabel("Monte Carlo $p$-value (fitted reference)"); ax[1].set_ylabel("density")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "fig_power.png"), dpi=200)
else:
    macros["powerText"] = "[Power study pending.]"
    if not os.path.exists(os.path.join(HERE, "figures", "fig_power.png")):
        fig = plt.figure(figsize=(6, 2)); fig.text(.5, .5, "pending", ha="center"); fig.savefig(os.path.join(HERE, "figures", "fig_power.png"))

# --------------------------------------------------------------- Figure 1
mr = pd.read_csv(os.path.join(RES, "theory_moons_replicates.csv"))
g = mr.groupby(["n", "K"]).agg(gm=("gap", "mean"), gs=("gap", "std"), dmax=("data_term", "max"),
                               bmin=("data_bound", "min"), rm=("ref_term", "mean")).reset_index()
base2 = mr[mr.K == 2].set_index(["n", "rep"]).ref_term
mr["dref"] = mr.ref_term.values - base2.loc[list(zip(mr.n, mr.rep))].values
mr["dref_s"] = mr.dref / np.sqrt(10 / mr.n)
dg = mr[mr.K > 2].groupby(["n", "K"]).agg(dm=("dref", "mean"), ds=("dref", "std"), sm=("dref_s", "mean"),
                                         ss=("dref_s", "std"), neg=("dref", lambda v: int((v <= 0).sum())),
                                         cnt=("dref", "size")).reset_index()
dg.to_csv(os.path.join(RES, "theory_moons_delta_ref.csv"), index=False)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for n_, c in zip((600, 2400, 9600), ("#1f5f9e", "#b5452a", "#3d8a4a")):
    d_ = dg[dg.n == n_]
    ax[2].errorbar(d_.K + {600: -0.12, 2400: 0, 9600: 0.12}[n_], d_.sm, yerr=d_.ss, color=c, marker="o", ms=4,
                   lw=1.6, capsize=2, label=f"n = {n_}")
    s = g[g.n == n_]
    ax[0].errorbar(s.K, s.gm, yerr=s.gs, color=c, marker="o", ms=4, lw=1.6, capsize=2, label=f"n = {n_}")
    ax[1].plot(s.K, s.dmax, color=c, marker="o", ms=4, lw=1.6, label=f"data term, n = {n_}")
    ax[1].plot(s.K, s.bmin, color=c, ls="--", lw=1.2, label=f"bound, n = {n_}")
ax[0].set_xlabel("number of contiguous arcs K"); ax[0].set_ylabel("gap (mean ± SD)")
ax[1].set_xlabel("number of contiguous arcs K"); ax[1].set_ylabel("x / q")
ax[2].axhline(0, color="0.6", lw=0.8)
ax[2].set_xlabel("K (versus the 2-arc curve partition)"); ax[2].set_ylabel(r"$\Delta_{ref}\,/\,(k/n)^{1/2}$ (mean ± SD)")
for a in ax:
    a.legend(fontsize=7, frameon=False)
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "fig_theorem5.png"), dpi=200)
inc = mr.pivot_table(index=["n", "rep"], columns="K", values="gap")
mono = pd.Series((np.diff(inc.values, axis=1) > 0).all(1), index=inc.index).groupby("n").mean()
macros["moonReps"] = str(mr.rep.nunique())
macros["moonRefA"], macros["moonRefB"], macros["moonRefC"] = [f"{g[(g.n == n_) & (g.K == 2)].rm.iloc[0]:.3f}" for n_ in (600, 2400, 9600)]
macros["moonMonoA"] = f"{int(round(mono[600] * mr.rep.nunique()))} of {mr.rep.nunique()}"
macros["moonDrefNeg"] = str(int(dg.neg.sum())); macros["moonDrefTot"] = str(int(dg.cnt.sum()))
_neg, _tot = int(dg.neg.sum()), int(dg.cnt.sum())
macros["moonDrefPosText"] = f"in all {_tot}" if _neg == 0 else f"in all but {_neg} of {_tot}"
# same-candidate secondary experiment (Round 3, A01)
sc = pd.read_csv(os.path.join(RES, "theory_same_candidate.csv"))
scK = sc[sc.K > 2]
scP = scK[scK.star_ok.astype(bool) & scK.refinement.astype(bool) & (scK.cross_edges == 0)]
macros["scTot"] = str(len(scK)); macros["scPass"] = str(len(scP))
macros["scCross"] = str(int(sc.cross_edges.max()))
macros["scDrefPos"] = str(int((scP.delta_ref > 0).sum())); macros["scGapPos"] = str(int((scP.gap_diff > 0).sum()))
_st = sc[sc.K == 2].groupby("algo").star_ok.mean()
macros["scStarGenie"] = f"{100*_st['genie']:.0f}\\%"; macros["scStarSpectral"] = f"{100*_st['spectral']:.0f}\\%"
macros["scStarAverage"] = f"{100*_st['average']:.0f}\\%"
_g = scP[scP.K == 4].assign(sd=lambda t: t.delta_ref / np.sqrt(10 / t.n)).groupby(["algo", "n"]).sd.agg(["mean", "std"])
macros["scScaledGenie"] = ", ".join(f"{_g.loc[('genie', n_), 'mean']:.2f} ({_g.loc[('genie', n_), 'std']:.2f})" for n_ in (600, 1200, 2400, 4800))
macros["scScaledSpectral"] = ", ".join(f"{_g.loc[('spectral', n_), 'mean']:.2f} ({_g.loc[('spectral', n_), 'std']:.2f})" for n_ in (600, 1200, 2400, 4800))
_cm = sc[sc.K > 2].groupby("algo").refinement.mean()
macros["scRefKmeans"] = f"{100*_cm['kmeans']:.0f}\\%"; macros["scRefWard"] = f"{100*_cm['ward']:.0f}\\%"
macros["moonDrefScaled"] = ", ".join(f"{dg[(dg.n == n_) & (dg.K == 4)].sm.iloc[0]:.2f}" for n_ in (600, 2400, 9600))

# ------------------------------------------------ changes from revision 1 (R04 correction)
R1 = os.path.join(RES, "rev1_asymmetric_pool")
o_sel = {sp: pd.read_csv(os.path.join(R1, f"{sp}_selections.csv")) for sp in ("test", "bench")}
def summ(S):
    st_, sb_ = S["test"][~S["test"].null], S["bench"]
    nul_ = S["test"][S["test"].null]
    g = lambda d, m: d[d.method == m]
    return {"Synthetic regret, RC-NNA": f3(g(st_, "NC_combined").regret.mean()),
            "Benchmark regret, RC-NNA": f3(g(sb_, "NC_combined").regret.mean()),
            "Synthetic regret, $\\Gamma$ only": f3(g(st_, "abl_gamma_only").regret.mean()),
            "Benchmark regret, $\\Gamma$ only": f3(g(sb_, "abl_gamma_only").regret.mean()),
            "Benchmark regret, no $K=1$ decision": f3(g(sb_, "NC_combined_noKtest").regret.mean()),
            "Null test sets with $K=1$ (of 35)": str(int((g(nul_, "NC_combined").K_sel == 1).sum())),
            "Benchmark $K=1$ reports (of 49)": str(int((g(sb_, "NC_combined").K_sel == 1).sum()))}
old, new = summ(o_sel), summ(sel)
ocal = pd.read_csv(os.path.join(R1, "calibration_decisions.csv"))
for i, nm in enumerate(NULLS):
    key = f"Fitted null rejection, {NULLNAME[nm]} (\\%)"
    old[key] = f"{100 * ocal[(ocal['mode'] == 'fitted') & (ocal.cell == i)].reject.mean():.1f}"
    new[key] = f"{100 * cal[(cal['mode'] == 'fitted') & (cal.cell == i)].reject.mean():.1f}" if len(cal) else "--"
okn = [ocal[(ocal["mode"] == "known") & (ocal.cell == i)].reject.mean() for i in range(5)]
nkn_ = [cal[(cal["mode"] == "known") & (cal.cell == i)].reject.mean() for i in range(5)] if len(cal) else [np.nan]
old["Known null rejection range (\\%)"] = f"{100 * min(okn):.1f}--{100 * max(okn):.1f}"
new["Known null rejection range (\\%)"] = f"{100 * np.nanmin(nkn_):.1f}--{100 * np.nanmax(nkn_):.1f}"
opw = pd.read_csv(os.path.join(R1, "power_summary.csv"))
if len(pw):
    for dl in (3.5, 5.0):
        old[f"Mean power, $\\delta={dl:g}$ (\\%)"] = f"{100 * opw[(opw.kind == 'mix2') & (opw.delta == dl)].power.mean():.0f}"
        new[f"Mean power, $\\delta={dl:g}$ (\\%)"] = f"{100 * pr[(pr.kind == 'mix2') & (pr.delta == dl)].power.mean():.0f}"
chg = pd.DataFrame({"revision 1": old, "revision 2": new})
chg.to_csv(os.path.join(RES, "changes_rev1_rev2.csv"))
write("tab_changes.tex", r"""\begin{table}[t]
\centering\footnotesize
\caption{Effect of the pool correction (Section~\ref{sec:mc}): results of the previous implementation (revision 1) and of the corrected, permutation-equivariant implementation (revision 2) on the same stored runs. All other tables report revision 2.}
\label{tab:changes}
\begin{tabular}{lcc}
\toprule
Quantity & Revision 1 & Revision 2 \\
\midrule
""" + "\n".join(f"{k} & {r['revision 1']} & {r['revision 2']} \\\\" for k, r in chg.iterrows()) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ------------------------------------------------------------- scalability
sp = os.path.join(RES, "scalability.csv")
if os.path.exists(sp):
    sc = pd.read_csv(sp)
    piv = sc.groupby(["n", "d"]).median(numeric_only=True).reset_index()
    rows = [f"{int(r.n)} & {int(r.d)} & {r.graph:.2f} & {r.grid:.2f} & {r.score:.3f} & {r.refgen:.3f} & "
            f"{r.per_ref:.2f} & {r.total_R50 / 60:.1f} & {r.mem_mb:.0f} \\\\" for r in piv.itertuples()]
    write("tab_scal.tex", r"""\begin{table}[t]
\centering\small
\caption{Median wall-clock time in seconds over three repetitions (one CPU core) by component, for one data set or one reference set, and total for $R=50$ in minutes. Graph: $k$-NN graph ($k\le40$); grid: all 92 candidates; score: $\kappa$ profile of all candidates; ref.: generating one reference set; per reference: generation, graph, grid and scoring. Memory: peak resident memory of the process.}
\label{tab:scal}
\begin{tabular}{rrccccccc}
\toprule
$n$ & $d$ & Graph & Grid & Score & Ref. & Per reference & Total $R=50$ (min) & Memory (MB) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")
    hw = open(os.path.join(RES, "scalability_hardware.txt")).read().strip() if os.path.exists(os.path.join(RES, "scalability_hardware.txt")) else ""
    big = piv.sort_values("total_R50").iloc[-1]
    macros["scalText"] = (
        "Table~\\ref{tab:scal} reports measured times; they are empirical and depend on the implementation "
        f"and hardware ({hw}). The total cost is $(R+1)$ times the cost of running the candidate grid once, plus "
        "$(R+1)$ constructions of the $k$NN graph at the largest scale in $S$ (the smaller scales are nested in it) and "
        "$O(|S|\\,nk)$ scoring per candidate and member; the grid dominates in our measurements. The largest configuration measured "
        f"($n={int(big.n)}$, $d={int(big.d)}$) needed about {big.total_R50 / 60:.0f} minutes for $R=50$ on one core; "
        "the $R$ reference runs are independent and parallelise trivially. The baselines need one grid plus their own "
        f"scoring (8.7 s for all twelve at $n=600$). Peak memory was {piv.mem_mb.max():.0f} MB; hierarchical linkage needs memory "
        "and time at least quadratic in $n$ ($O(n^2)$ for the linkage methods used here), so the grid as used here suits data sets of moderate size.")
else:
    write("tab_scal.tex", "")
    macros["scalText"] = ("At $n=600$, clustering one reference set with all 92 candidates took 0.42 s on one CPU core, "
                          "so $R=50$ costs about 21 s per data set. [Scalability study pending.]")

# ------------------------------------------------ Round 3 (B06-B07): benchmark K=1 cases
k1 = pd.read_csv(os.path.join(RES, "bench_k1_cases.csv"))
lines = []
for _, r_ in k1.iterrows():
    t0 = "$-\\infty$" if not np.isfinite(r_.T0) else f"{r_.T0:.3f}"
    gate = {"T0<=0": "$T_0\\le0$", "p>alpha": "$p>\\alpha$"}.get(r_.gate, r_.gate)
    lines.append(f"{r_.dataset} & {int(r_.n)} & {int(r_.K_true)} & {t0} & {r_.p:.3f} & {gate} & "
                 f"{r_.algo_noK}, $K={int(r_.K_noK)}$ & {r_.ari_noK:.3f} & {r_.oracle:.3f} \\\\")
write("tab_k1cases.tex", r"""\begin{table}[t]
\centering\small
\caption{Benchmark data sets on which \rcnna{} reported $K=1$ (uniform reference, $R=50$, $\alpha=0.05$). $T_0$: selected gap on the observed data; $p$: Monte Carlo p-value; gate: the condition that produced $K=1$; candidate and ARI: the partition \rcnna{} selects when the $K=1$ decision is dropped; oracle: best ARI in the candidate grid. With $R=50$ the smallest attainable p-value above $\alpha$ is $3/51=0.059$.}
\label{tab:k1cases}
\begin{tabular}{lrrrrllrr}
\toprule
Data set & $n$ & $K^\ast$ & $T_0$ & $p$ & Gate & Candidate without gate & ARI & Oracle ARI \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}""")
macros["kOnePnear"] = str(int(((k1.gate == "p>alpha") & (k1.p <= 0.08)).sum()))
macros["kOnePgate"] = str(int((k1.gate == "p>alpha").sum()))

# ------------------------------------------------ Round 3 (B01): clusterability tests
_cb = os.path.join(RES, "clusterability_rows.csv")
if os.path.exists(_cb):
    CB = pd.read_csv(_cb)
    grid = design["power_grid"]
    def grp(c):
        g = grid[c]
        if g["kind"] != "mix2":
            return "curves"
        return "mix_hi" if g["delta"] >= 5 else "mix_lo"
    def cdim(c):
        g = grid[c]; return g["d"] if g["kind"] == "mix2" else 2
    fit = CB[CB["mode"] == "fitted"].copy(); pw = CB[CB["mode"] == "power"].copy(); mt = CB[CB["mode"] == "matched"].copy()
    pw["grp"] = pw.cell.map(grp); pw["dim"] = pw.cell.map(cdim)
    meths = [("RC-NNA (frozen, $R=50$)", lambda t: t.rc_reject.astype(bool)),
             ("Hopkins, Beta$(m,m)$", lambda t: t.hw_p_nom <= 0.05),
             ("Hopkins, reference MC", lambda t: t.hw_p_mc <= 0.05),
             ("Dip-dist, tabulated", lambda t: t.dip_p_nom <= 0.05),
             ("Dip-dist, reference MC", lambda t: t.dip_p_mc <= 0.05)]
    def cell_txt(k, n):
        return f"{k}/{n}"
    def pct(k, n):
        lo, hi = wilson(k, n); return f"{100*k/n:.0f} [{100*lo:.0f},{100*hi:.0f}]"
    L1 = []
    for nm, fn in meths:
        sz = [f"{100*fn(fit[fit.cell == ci]).mean():.1f}" for ci in range(len(NULLS))]
        pwr = []
        for g in ("mix_lo", "mix_hi", "curves"):
            t = pw[pw.grp == g]; k = int(fn(t).sum()); pwr.append(pct(k, len(t)))
        L1.append(nm + " & " + " & ".join(sz) + " & " + " & ".join(pwr) + r" \\")
    # matched size: thresholds from independent N(0, I_d) nulls
    L2 = []; ms_macro = {}
    if len(mt):
        for nm, col, kind in [("RC-NNA ($p$ only)", "rc_p", "p"), ("Hopkins (Wright)", "hw0", "stat"), ("Dip-dist", "d0", "stat")]:
            thr, size = {}, {}
            for d_ in (2, 10):
                v = mt[mt.cell == d_][col].values
                if kind == "stat":
                    thr[d_] = np.quantile(v, 0.95); size[d_] = (v > thr[d_]).mean()
                else:
                    cands = np.unique(v); okc = [c for c in cands if (v <= c).mean() <= 0.05]
                    thr[d_] = max(okc) if okc else -1.0; size[d_] = (v <= thr[d_]).mean()
            def rej(t):
                out = []
                for _, r_ in t.iterrows():
                    val = r_[col]; th = thr[int(r_.dim)]
                    out.append(val > th if kind == "stat" else val <= th)
                return np.array(out, bool)
            pwr = []
            for g in ("mix_lo", "mix_hi", "curves"):
                t = pw[pw.grp == g]; k = int(rej(t).sum()); pwr.append(pct(k, len(t)))
            nnull = (mt.cell == 2).sum(), (mt.cell == 10).sum()
            L2.append(f"{nm} & {100*size[2]:.1f} & {100*size[10]:.1f} & " + " & ".join(pwr) + r" \\")
            ms_macro[nm] = pwr
        macros["clMatchedN"] = str(int((mt.cell == 2).sum()))
    write("tab_clust.tex", r"""\begin{table}[t]
\centering\small
\caption{Clusterability tests on the data of Section~\ref{sec:calib} (secondary analysis; \rcnna{} unchanged). Top: rejection rate (\%) on the five fitted-null families (500 data sets each) and power (\%, Wilson 95\% interval) on the alternatives: two-Gaussian mixtures with separation $\delta\le3.5$ (720 data sets), $\delta=5$ (240), and moons/circles (120). Reference MC: the same 50 uniform PCA-box reference sets as \rcnna{}. Bottom: comparison at a common nominal calibration target of 5\%: each threshold was set on independent $N(0,I_d)$ null sets ($d=2,10$; """ + macros.get("clMatchedN", "0") + r""" each) and applied to alternatives of the same $d$ (moons/circles: $d=2$). The first two columns are the rejection rates achieved on those calibration sets; they differ across methods and dimensions because the rank $p$-value of \rcnna{} is discrete, so the power columns are not at exactly matched size. \rcnna{} ($p$ only): the rank $p$-value alone, without the gate $T_0>0$. Top: for the Gaussian and $t_3$ families the uniform reference is misspecified, so the entries are empirical rejection rates, not type I error rates. Hopkins: $m=60$, distances to the power $d$, probes in the axis-aligned bounding box \cite{wright2022}; dip-dist: dip of all pairwise distances \cite{adolfsson2019}.}
\label{tab:clust}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrlll}
\toprule
 & \multicolumn{5}{c}{Rejection on fitted nulls (\%)} & \multicolumn{3}{c}{Power (\%)} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}
Method & U2 & U5 & G2 & AG10 & $t_3$ & $\delta\le3.5$ & $\delta=5$ & curves \\
\midrule
""" + "\n".join(L1) + r"""
\midrule
 & \multicolumn{2}{c}{Calib.\ rate $d=2$ / $10$} & & & & & & \\
""" + "\n".join(l.replace(" & ", " & ", 1) for l in [x.split(" & ", 3)[0] + " & " + x.split(" & ", 3)[1] + " & " + x.split(" & ", 3)[2] + " & & & & " + x.split(" & ", 3)[3] for x in L2]) + r"""
\bottomrule
\end{tabular}
\end{table}""")
    macros["clHopNomG"] = f"{100*(fit[fit.cell == 2].hw_p_nom <= 0.05).mean():.0f}\\%"
    macros["clDipMcT"] = f"{100*(fit[fit.cell == 4].dip_p_mc <= 0.05).mean():.0f}\\%"
    macros["clHopMcT"] = f"{100*(fit[fit.cell == 4].hw_p_mc <= 0.05).mean():.0f}\\%"

with open(os.path.join(HERE, "numbers.tex"), "w") as fh:
    for k, v in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("ok", {k: (v[:60] if isinstance(v, str) else v) for k, v in macros.items()})
