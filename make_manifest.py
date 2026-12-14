"""Revision R14: reproducibility manifest (SHA-256 of code, configs, data and
result summaries; software versions; seed rules; regeneration commands)."""
import hashlib, json, os, glob, platform, sys, datetime
ROOT = os.path.dirname(os.path.abspath(__file__))
def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
groups = {"code": ["ncm/*.py", "experiments/*.py", "tests/*.py", "make_manifest.py", "../manuscript/make_tables.py"],
          "config": ["protocol_frozen.json", "results/calibration_design.json", "data/manifest_benchmark.json"],
          "data": ["data/raw/**/*"],
          "results": ["results/*.csv", "results/*.json"],
          "environment": ["requirements.txt", "requirements-lock.txt", "results/environment_platform.txt", "LICENSE", "LICENSE-DATA.md", "README.md"]}
man = {"created": datetime.datetime.utcnow().isoformat() + "Z", "python": sys.version.split()[0],
       "platform": platform.platform()}
import numpy, scipy, sklearn, genieclust, pandas
man["packages"] = {m.__name__: m.__version__ for m in (numpy, scipy, sklearn, genieclust, pandas)}
try:
    import importlib.metadata as im; man["packages"]["hdbscan"] = im.version("hdbscan")
except Exception:
    pass
for g, pats in groups.items():
    files = sorted({f for p in pats for f in glob.glob(os.path.join(ROOT, p), recursive=True) if os.path.isfile(f)})
    man[g] = {os.path.relpath(f, ROOT): h(f) for f in files}
man["seeds"] = {"synthetic": "rng = default_rng(10000*(family_index+1) + 100*config + seed); dev seeds 0-2, test seeds 3-9",
                "references": "default_rng(1000 + seed) per data set (seed = 0 for benchmark)",
                "candidates": "fixed random_state = data-set seed for every pool member",
                "calibration": "see results/calibration_design.json"}
man["commands"] = ["python -m pytest tests -q",
                   "python experiments/run_all.py dev 10 uniform,gaussian,idmatch; python experiments/run_all.py test; python experiments/run_all.py bench",
                   "python experiments/calibration.py fitted 4; python experiments/calibration.py known 4; python experiments/calibration.py power 4",
                   "python experiments/observed_full.py test bench dev calib; python experiments/calib_ref_keff.py 4",
                   "python experiments/evaluate.py test; python experiments/evaluate.py bench; python experiments/evaluate.py dev; python experiments/stats.py",
                   "python experiments/rq3_restricted.py test; python experiments/rq3_restricted.py dev",
                   "python experiments/common_support.py; python experiments/matched_noise.py 4",
                   "python experiments/theory_moons_check.py; python experiments/theory_moons_replicates.py; python experiments/scalability.py",
                   "python ../manuscript/make_tables.py; cd ../manuscript && pdflatex main.tex",
                   "python experiments/rerun_check.py 4"]
man["notes"] = ["Code was not under version control; file hashes identify the exact version.",
                "Primary protocol frozen in protocol_frozen.json before any test result; combined_rule rewritten in revision 1 "
                "for max kbar <= 0 (no effect on any reported result).",
                "Revision 2: Monte Carlo pool made permutation-equivariant (analysis.pool_arrays); revision-1 results kept in "
                "results/rev1_asymmetric_pool/; effect in results/changes_rev1_rev2.csv."]
man["licences"] = {"code": "MIT (LICENSE)", "results": "CC BY 4.0 (LICENSE-DATA.md)", "benchmark data": "clustering-data-v1 terms"}
json.dump(man, open(os.path.join(ROOT, "results", "reproducibility_manifest.json"), "w"), indent=1)
print({g: len(man[g]) for g in groups})
