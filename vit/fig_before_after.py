"""Before/after figure for the pipeline slide: one REAL and one FAKE CIFAKE test image
shown as each model input (raw, aug, res, fft), using D's shared preprocessing.

Run from the repo root:  python vit/fig_before_after.py [--real IDX] [--fake IDX]
Output: results/vit/compare/before_after.png
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from preprocess import jpeg, blur, residual_image, fft_image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--real", type=int, default=None, help="test idx of a REAL image")
ap.add_argument("--fake", type=int, default=None, help="test idx of a FAKE image")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

with np.load(f"{ROOT}/data/cifake_split.npz") as d:
    X, y = d["X_test"], d["y_test"]
rng = np.random.default_rng(args.seed)
real = args.real if args.real is not None else int(rng.choice(np.flatnonzero(y == 0)))
fake = args.fake if args.fake is not None else int(rng.choice(np.flatnonzero(y == 1)))

# aug is random during training; show one fixed draw so the slide is reproducible
AUG_Q, AUG_S = 60, 1.0
COLS = [("raw", "#f8fafc", "original 32×32", lambda x: x),
        ("aug", "#fbbf24", f"JPEG q{AUG_Q} + blur σ{AUG_S}", lambda x: blur(jpeg(x, AUG_Q), AUG_S)),
        ("res", "#22d3ee", "noise residual", residual_image),
        ("fft", "#f472b6", "log FFT spectrum", fft_image)]
ROWS = [("REAL", real), ("FAKE", fake)]

BG, INK, MUTED = "#0b1020", "#f8fafc", "#94a3b8"
fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.5), dpi=250,
                         gridspec_kw=dict(left=.15, right=.99, top=.84, bottom=.08,
                                          wspace=.08, hspace=.12))
fig.patch.set_facecolor(BG)
for r, (name, idx) in enumerate(ROWS):
    for c, (key, color, sub, f) in enumerate(COLS):
        ax = axes[r, c]
        ax.imshow(f(X[idx]), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("#334155")
        if r == 0:
            ax.set_title(f"{key}\n", color=color, fontsize=13, fontweight="bold", pad=2)
            ax.text(.5, 1.04, sub, transform=ax.transAxes, ha="center", va="bottom",
                    color=MUTED, fontsize=7.5)
        if c == 0:
            ax.set_ylabel(f"{name}\nidx {idx}", color=INK, fontsize=10, fontweight="bold",
                          rotation=0, ha="right", va="center", labelpad=8)

out = f"{ROOT}/results/vit/compare/before_after.png"
fig.savefig(out, facecolor=BG)
print("REAL idx", real, "| FAKE idx", fake, "->", out)
