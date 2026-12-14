# RC-NNA: Reference-Calibrated Nearest-Neighbour Agreement — code and results

Supplementary code and results for the manuscript
"Reference-Calibrated Nearest-Neighbour Agreement: Exact Merge Bias, Conditional Split Bias and Clusterability Testing".
The method is called **RC-NNA** in the paper; the code package is `ncm` and method keys start with `NC_`
(names kept so that earlier results stay reproducible). `NC_combined` = RC-NNA.

Licences: code MIT (`LICENSE`); results, figures and generated data CC BY 4.0 (`LICENSE-DATA.md`);
benchmark data keep the licence of clustering-data-v1 v1.2.0 and are not redistributed
(download script `data/download_benchmark.py` with SHA-256 check).

## Environment
Python 3.13.18; package versions in `requirements.txt` (exact freeze in `requirements-lock.txt`);
platform in `results/environment_platform.txt` (Linux x86_64, 4 CPU cores, 15 GB RAM).
```
pip install -r requirements.txt
python data/download_benchmark.py  # fetch the 49 benchmark files (not redistributed) and verify SHA-256
python -m pytest tests -q          # 78 tests (log: results/test_log_r4.txt)
```

## File index
| Path | Content |
|---|---|
| `ncm/core.py` | κ_k, exact permutation moments, pairwise decomposition, reference generators, combined rule |
| `ncm/candidates.py` | candidate grid (k-means, Ward, average, spectral, GMM, Genie K=2..15; DBSCAN, HDBSCAN) |
| `ncm/baselines.py` | Silhouette, Davies–Bouldin, Calinski–Harabasz, Dunn, DuNN, WCNN, CVNN, DBCV, DSI, S_Dbw, kNN modularity, Gap (log W) |
| `ncm/data.py` | synthetic generators and clustering-data-v1 loader |
| `ncm/runner.py` | all quantities for one data set and its reference pool → `results/raw/<split>/*.pkl` |
| `ncm/analysis.py` | symmetric pool (`pool_arrays`, `gamma_pool`, `pool_scores`), rank p-value, RC-NNA (`select_nc`), evaluation |
| `tests/test_core.py` | unit tests: exact moments (exhaustive), decomposition, merge theorem, invariance, selection edge cases, pool permutation equivariance (also end-to-end from raw data), all-invalid pools, empty scale set, failed reference runs |
| `protocol_frozen.json` | protocol frozen before any test result |
| `data/manifest_benchmark.json`, `data/download_benchmark.py` | benchmark URLs and SHA-256; download + verification script (files go to `data/raw/`, not distributed) |
| `make_archive.py` | builds `../archive/RC-NNA_v<version>.zip` (code, configs, manuscript sources, result summaries) and `SHA256SUMS.txt` |
| `experiments/coverage_audit.py` | (rev. 3, A04) baseline coverage on valid candidates → `results/baseline_coverage_audit.csv` |
| `experiments/clusterability_baselines.py` | (rev. 3, B01) Hopkins (Wright 2022) and dip-dist on the calibration/power data; `stats`, `hopkins2`, `matched`, `summary` → `results/clusterability_rows.csv` (set `CB_DIR` to read a local copy of the raw files) |
| `experiments/bench_k1_cases.py` | (rev. 3, B06–B07) the 5 benchmark K=1 cases → `results/bench_k1_cases.csv` |
| `experiments/theory_same_candidate.py` | (rev. 3, A01) same-candidate check of Theorem 5 → `results/theory_same_candidate.csv` |
| `experiments/run_all.py` | raw runs: dev / test / bench |
| `experiments/observed_full.py` | (rev. 2) κ of every candidate on the observed member → `*.obs.npz` |
| `experiments/calib_ref_keff.py` | (rev. 2) non-noise cluster counts on calibration references → `*.refk.npz` |
| `experiments/evaluate.py`, `stats.py` | selections, regret, Friedman/Wilcoxon/Holm, bootstrap |
| `experiments/calibration.py` | null calibration (fitted 5×500, known 5×100) and power study (36 cells × 30) → `results/raw/calib/` |
| `experiments/common_support.py` | (rev. 2, R13) pairwise common-support comparison |
| `experiments/matched_noise.py` | (rev. 2, R14) matched noise-handling protocols → `results/raw/noise_A/` |
| `experiments/baseline_noise_sensitivity.py` | rev. 1 sensitivity analysis (superseded by matched_noise.py, kept for the record) |
| `experiments/rq3_restricted.py` | pilot candidate set, uniform vs ID-matched reference |
| `experiments/theory_moons_*.py`, `theory_scaling.py` | numerical illustration of Theorem 5 |
| `experiments/scalability.py` | running times (n up to 3000) |
| `experiments/rerun_check.py` | (rev. 2, R21) independent re-run of a random sample of raw results |
| `make_manifest.py` | SHA-256 manifest of code, configs, data and results |
| `manuscript/make_tables.py` (repository) or `../manuscript/make_tables.py` (archive) | every table, figure and number quoted in the manuscript; finds `results/` in either layout (override with `RCNNA_RESULTS`) |
| `experiments/audit_r4.py` | (rev. 4, A01) independent re-implementation of the scoring map; checks every stored pool (production vs re-implementation, permutation equivariance, reference reordering) → `results/audit_r4_pools.{csv,txt}`; regenerates Tables 3, 4 and 7 from the raw results → `results/audit_r4_tables.txt` |
| `tests/test_audit_r4.py` | (rev. 4, A01) 56 tests: production vs re-implementation on random pools with failed, all-failed, one-cluster(+noise), tied and T = −∞ cases; equivariance with ties; known-null references independent of the observed data |
| `results/rev1_asymmetric_pool/` | results of revision 1 (pool not permutation-equivariant), kept for comparison |
| `results/changes_rev1_rev2.csv` | effect of the pool correction |
| `results/rerun_check.json` | outcome of the independent re-run |
| `results/reproducibility_manifest.json` | hashes, versions, seeds, commands |

## Regenerate everything
Raw runs (about 12 CPU-hours in total on 4 cores):
```
python experiments/run_all.py dev 10 uniform,gaussian,idmatch
python experiments/run_all.py test        # frozen: uniform R=50, idmatch R=20, gaussian R=20
python experiments/run_all.py bench
python experiments/calibration.py fitted 4; python experiments/calibration.py known 4; python experiments/calibration.py power 4
python experiments/observed_full.py test bench dev calib
python experiments/calib_ref_keff.py 4
python experiments/matched_noise.py 4
python experiments/theory_moons_replicates.py; python experiments/scalability.py
```
Analysis from the raw results (minutes):
```
python experiments/evaluate.py test; python experiments/evaluate.py bench; python experiments/evaluate.py dev
python experiments/stats.py
python experiments/rq3_restricted.py test; python experiments/rq3_restricted.py dev
python experiments/common_support.py
python experiments/matched_noise.py 1     # uses the cache
python manuscript/make_tables.py --calib    # (archive layout: ../manuscript/make_tables.py)   # --calib recomputes the 4,080 calibration decisions; without it the stored decisions are reused
cd ../manuscript && pdflatex main.tex && pdflatex main.tex
python make_manifest.py
```
Verification: `python experiments/rerun_check.py 4` re-runs a random 10% of test/benchmark data sets
and 2% of the calibration data sets from scratch and compares all stored arrays.

## Seeds
Synthetic data: `default_rng(10000*(family_index+1) + 100*config + seed)`, development seeds 0–2, test seeds 3–9.
References: `default_rng(1000 + seed)` per data set and reference type (seed 0 for benchmarks).
Candidates: `random_state = seed` for every pool member. Calibration: `7_000_000 + 10_000*mode + 1_000*cell + rep`,
references `+ 500_000` (see `results/calibration_design.json`). Benchmarks larger than 1500 points are subsampled with seed 12345;
points labelled noise in `labels0` are removed.

## Deviations and corrections
- CVDD and CDbw not included (no implementation we could verify). UCI Seeds not used (host not reachable).
- τ changed 0.9 → 0.95 and the DBSCAN ε rule re-applied on references at Gate B, before freezing (`protocol_frozen.json`).
- Revision 1: `combined_rule` rewritten for max κ̄ ≤ 0 (no reported result affected).
- Revision 2: the Monte Carlo pool is now permutation-equivariant. A run is valid on a pool member iff it has ≥2 non-noise
  clusters; successful runs with fewer clusters enter reference means with κ = 0; failed runs are excluded; the rule is the
  same for every member. Revision 1 restricted candidates by their validity on the observed member only. Frozen choices unchanged.

## Archive and clean re-run (revision 3)
`python make_archive.py 1.0.0` writes `../archive/RC-NNA_v1.0.0.zip` and its SHA-256 in `../archive/SHA256SUMS.txt`;
the zip also lists the SHA-256 of every file it contains. The raw caches in `results/raw/` (about 770 MB) are
not in the zip; they are regenerated by the commands above. A clean re-run (fresh virtual environment from
`requirements.txt`, benchmark download, tests, independent re-run sample) is recorded in `results/clean_rerun_r3.txt`.
Repository: https://github.com/wiwat-na/RC-NNA (release v1.0.0-rc4). Archive DOI: none yet.

## Code audit and fresh-environment check (revision 4)
`python experiments/audit_r4.py pools 4` and `python experiments/audit_r4.py tables 4` (need `results/raw/`; set
`AUDIT_RAW` for a local copy). Outcome: decisions and p-values of the production code and of the independent
re-implementation agree on all 4,409 stored pools (280 test, 49 benchmark, 4,080 calibration/power); scores differ by
≤ 5e-16; permuting a pool permutes the scores exactly; reordering references leaves every decision unchanged;
Tables 3, 4 and 7 regenerated from the raw results equal the published tables. Fresh-environment check from the public
repository (anonymous clone, new virtual environment, benchmark download, tests, re-run sample, tables):
`results/clean_rerun_r4.txt`.
