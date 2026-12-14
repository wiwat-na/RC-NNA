"""Usage: python experiments/figures.py <tag>  (reads results/<tag>_*.csv)"""
import os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1]
S = pd.read_csv(os.path.join(ROOT, "results", f"{tag}_summary.csv"), index_col=0)
F = pd.read_csv(os.path.join(ROOT, "results", f"{tag}_regret_by_family.csv"), index_col=0)
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, TXT = "#257de0", "#b5b5b5", "#191919"

# 1. mean regret per method (horizontal bars, proposed in blue)
S = S.sort_values("regret_mean")
fig, ax = plt.subplots(figsize=(6.5, 0.24 * len(S) + 0.8))
col = [BLUE if m.startswith("NC_") else GREY for m in S.index]
ax.barh(range(len(S)), S.regret_mean, color=col, height=0.7)
ax.set_yticks(range(len(S)), S.index)
ax.invert_yaxis()
for i, v in enumerate(S.regret_mean):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7, color=TXT)
ax.set_xlabel("Mean selection regret (oracle ARI − selected ARI), lower is better")
ax.grid(axis="x", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
ax.set_title(f"{tag}: selection regret on datasets with structure", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", f"{tag}_regret.png"), dpi=160)

# 2. regret by family heatmap (single-hue sequential)
fig, ax = plt.subplots(figsize=(1.0 * F.shape[1] + 2.5, 0.24 * len(F) + 1))
im = ax.imshow(F.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(F.shape[1]), F.columns, rotation=40, ha="right")
ax.set_yticks(range(len(F)), F.index)
for i in range(F.shape[0]):
    for j in range(F.shape[1]):
        v = F.values[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.55 else TXT)
fig.colorbar(im, ax=ax, fraction=0.03, label="mean regret")
ax.set_title(f"{tag}: mean regret by family", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", f"{tag}_regret_by_family.png"), dpi=160)
print("saved")
