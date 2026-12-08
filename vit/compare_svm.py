"""Compare ViT-B/16 with the SVM baseline from the shared result CSVs.

Covers what the plan (section 5) asks for in the baseline-vs-ViT comparison:
  - Acc / P / R / F1 / AUC for every experiment on every test set (Tables 1-3)
  - confusion matrix of the best SVM and the best ViT (best = clean-test AUC)
  - ROC curves of both on clean, the hardest degradation and other generators
Outputs go to results/vit/compare/.
"""
import glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/vit/compare"
os.makedirs(OUT, exist_ok=True)

FILES = sorted(glob.glob(f"{ROOT}/results/svm/results/*.csv")
               + glob.glob(f"{ROOT}/results/vit/results/vit_b16_*__*.csv"))
TESTSETS = ["clean", "jpeg_q90", "jpeg_q70", "jpeg_q50", "blur_s0.5", "blur_s1.0", "blur_s1.5",
            "othergen_a", "othergen_b"]
TS_LABEL = ["clean", "JPEG q90", "JPEG q70", "JPEG q50", "blur σ0.5", "blur σ1.0", "blur σ1.5",
            "other gen (a)", "other gen (b)"]
EXPS = ["svm_fft", "svm_fft_aug", "svm_res", "svm_res_aug",
        "vit_b16_raw", "vit_b16_aug", "vit_b16_res", "vit_b16_fft"]

# --- metrics -----------------------------------------------------------------
scores, rows = {}, []
for f in FILES:
    exp, ts = os.path.basename(f)[:-4].split("__")
    d = pd.read_csv(f)
    y, s = d.y_true.values, d.y_score.values
    p = (s >= .5).astype(int)
    scores[exp, ts] = (y, s)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    rows.append(dict(exp=exp, testset=ts, n=len(d), acc=accuracy_score(y, p),
                     precision=precision_score(y, p, zero_division=0), recall=recall_score(y, p),
                     f1=f1_score(y, p), auc=roc_auc_score(y, s), tn=tn, fp=fp, fn=fn, tp=tp))
m = pd.DataFrame(rows)
m.to_csv(f"{OUT}/svm_vs_vit_metrics.csv", index=False)

# every experiment x every test set, one wide table per metric (Tables 1-3 of the plan)
for k in ["acc", "precision", "recall", "f1", "auc"]:
    m.pivot(index="exp", columns="testset", values=k).loc[EXPS, TESTSETS].round(4) \
        .to_csv(f"{OUT}/table_{k}.csv")

clean = m[m.testset == "clean"].set_index("exp")
best_svm = clean.loc[[e for e in EXPS if e.startswith("svm")], "auc"].idxmax()
best_vit = clean.loc[[e for e in EXPS if e.startswith("vit")], "auc"].idxmax()
print("best SVM:", best_svm, "| best ViT:", best_vit)

# --- style: matches the dark deck ------------------------------------------
BG, INK, MUTED, GRID = "#0b1020", "#f8fafc", "#94a3b8", "#1e293b"
C_SVM, C_VIT = "#e76624", "#338ced"            # categorical slots 2 / 1 (dark mode)
SEQ = LinearSegmentedColormap.from_list("blue", ["#131a2e", "#0f4a96", "#2370cd", "#519ced", "#9dc8f7"])
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#334155", "font.size": 12,
                     "font.family": "DejaVu Sans"})
NAME = {"svm_res": "SVM (res)", "svm_fft": "SVM (fft)", "svm_res_aug": "SVM (res+aug)",
        "svm_fft_aug": "SVM (fft+aug)", "vit_b16_raw": "ViT (raw)", "vit_b16_aug": "ViT (aug)",
        "vit_b16_res": "ViT (res)", "vit_b16_fft": "ViT (fft)"}


def cm_fig(exp, path):
    r = clean.loc[exp]
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=200)
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap=SEQ, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=20, color=INK,
                    fontweight="bold")
    ax.set_xticks([0, 1], ["REAL", "FAKE"]); ax.set_yticks([0, 1], ["REAL", "FAKE"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{NAME[exp]} · clean · Acc {r.acc:.3f}", color=INK, fontsize=13, pad=10)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


cm_fig(best_svm, f"{OUT}/cm_best_svm.png")
cm_fig(best_vit, f"{OUT}/cm_best_vit.png")

# --- ROC: best SVM vs best ViT on three test sets ------------------------------
panels = [("clean", "clean"), ("blur_s1.5", "blur σ 1.5"), ("othergen_a", "other gen (a)"),
          ("othergen_b", "other gen (b)")]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), dpi=200, sharey=True)
for ax, (ts, title) in zip(axes, panels):
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#475569")
    for exp, c in [(best_svm, C_SVM), (best_vit, C_VIT)]:
        y, s = scores[exp, ts]
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=2, color=c, label=f"{NAME[exp]}  AUC {roc_auc_score(y, s):.3f}")
    ax.set_title(title, color=INK, fontsize=14)
    ax.set_xlabel("false positive rate"); ax.grid(color=GRID, lw=.6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    leg = ax.legend(loc="lower right", frameon=False, fontsize=10.5)
    for t in leg.get_texts(): t.set_color(INK)
axes[0].set_ylabel("true positive rate")
fig.tight_layout(); fig.savefig(f"{OUT}/roc_svm_vs_vit.png"); plt.close(fig)

# --- AUC heatmap: every experiment x every test set ----------------------------
A = m.pivot(index="exp", columns="testset", values="auc").loc[EXPS, TESTSETS]
fig, ax = plt.subplots(figsize=(13, 5.6), dpi=200)
ax.imshow(A.values, cmap=SEQ, vmin=.4, vmax=1, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        v = A.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=12,
                color=INK if v < .9 else "#0b1020", fontweight="bold" if v < .5 else "normal")
ax.set_xticks(range(len(TESTSETS)), TS_LABEL)
ax.set_yticks(range(len(EXPS)), [NAME[e] for e in EXPS])
ax.axhline(3.5, color=BG, lw=6)                      # gap between SVM and ViT blocks
for x in (.5, 6.5): ax.axvline(x, color=BG, lw=6)    # clean | degraded | other generators
ax.tick_params(length=0); ax.xaxis.tick_top()
for sp in ax.spines.values(): sp.set_visible(False)
fig.text(.01, .01, "ROC-AUC, threshold-free. Bold = below 0.5 (worse than chance).", color=MUTED,
         fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/auc_all_experiments.png"); plt.close(fig)

pd.set_option("display.width", 220)
print(A.round(3).to_string())
for k in ["acc", "f1"]:
    print(k); print(m.pivot(index="exp", columns="testset", values=k).loc[EXPS, TESTSETS].round(3).to_string())
