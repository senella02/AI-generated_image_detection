"""ViT confusion matrix drawn in the same light style as A's SVM results slide."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(f"{ROOT}/results/vit/results/vit_b16_raw__clean.csv")
y, p = d.y_true.values, (d.y_score.values >= .5).astype(int)
cm = np.array([[np.sum((y == t) & (p == q)) for q in (0, 1)] for t in (0, 1)])
pct = cm / cm.sum(1, keepdims=True) * 100

INK, MUTED = "#0f172a", "#64748b"
DARK, LIGHT = "#1f5fae", "#c9dcf0"
fig = plt.figure(figsize=(5.8, 5.0), dpi=200)
fig.patch.set_alpha(0)
bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off")
bg.add_patch(FancyBboxPatch((.01, .01), .98, .98, boxstyle="round,pad=0,rounding_size=.03",
                            fc="white", ec="none", transform=bg.transAxes))
fig.text(.5, .92, "Confusion matrix", ha="center", fontsize=20, fontweight="bold", color=INK)
fig.text(.5, .865, "ViT-B/16 (raw) on clean CIFAKE", ha="center", fontsize=11, color=MUTED)
ax = fig.add_axes([.24, .2, .62, .6])
for i in range(2):
    for j in range(2):
        diag = i == j
        ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, fc=DARK if diag else LIGHT, ec="white", lw=3))
        c = "white" if diag else INK
        ax.text(j + .5, 1 - i + .58, f"{cm[i, j]:,}", ha="center", va="center", fontsize=22,
                fontweight="bold", color=c)
        ax.text(j + .5, 1 - i + .3, f"{pct[i, j]:.2f}%", ha="center", va="center", fontsize=10, color=c)
ax.set_xlim(0, 2); ax.set_ylim(0, 2)
ax.set_xticks([.5, 1.5], ["REAL", "FAKE"]); ax.set_yticks([1.5, .5], ["REAL", "FAKE"])
ax.tick_params(length=0, labelsize=10, colors=INK)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("Predicted label", fontsize=12, fontweight="bold", color=INK)
ax.set_ylabel("Actual label", fontsize=12, fontweight="bold", color=INK)
fig.text(.5, .05, "20,000 test images  ·  Percentages are within each actual class", ha="center",
         fontsize=9, color=MUTED)
fig.savefig(f"{ROOT}/results/vit/compare/cm_vit_light.png", transparent=True)
print(cm)
