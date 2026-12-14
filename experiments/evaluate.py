"""Usage: python experiments/evaluate.py {dev|test|bench} [R] [alpha]
Writes results/<split>_selections.csv and results/<split>_summary.csv"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from ncm import analysis as A

split = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "all" else None
alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
paths = sorted(glob.glob(os.path.join(ROOT, "results", "raw", split, "*.pkl")))
df = A.evaluate(paths, R=R, alpha=alpha)
tag = f"{split}" + (f"_R{R}" if R else "")
df.to_csv(os.path.join(ROOT, "results", f"{tag}_selections.csv"), index=False)

st = df[~df.null]
summ = st.groupby("method").agg(regret_mean=("regret", "mean"), regret_median=("regret", "median"),
                                top1_ari=("ari", "mean"),
                                exact_best=("regret", lambda r: (r <= 1e-9).mean()),
                                K_abs_err=("K_sel", lambda k: np.nan),
                                false_K1=("false_K1", "mean"))
st2 = st.assign(kerr=(st.K_sel - st.K_true).abs())
summ["K_abs_err"] = st2.groupby("method").kerr.mean()
if df.null.any():
    summ["null_K1_rate"] = df[df.null].groupby("method").correct_K1.mean()
summ = summ.sort_values("regret_mean")
summ.to_csv(os.path.join(ROOT, "results", f"{tag}_summary.csv"))
fam = st.pivot_table(index="method", columns="family", values="regret", aggfunc="mean")
fam = fam.loc[summ.index]
fam.to_csv(os.path.join(ROOT, "results", f"{tag}_regret_by_family.csv"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(len(paths), "datasets")
print(summ.round(3))
print(fam.round(3))
