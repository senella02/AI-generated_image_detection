"""Dataset EDA for CIFAKE (task 1.2). Produces figures + eda_stats.json.

Reads  data/cifake_split.npz            (always)
       data/{train,test}/{REAL,FAKE}/*.jpg  (optional, for the file-format check)
Writes baseline/figures/*.png and baseline/eda_stats.json

Usage: python baseline/eda.py
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "figures"
SEED = 42
NAMES = {0: "REAL", 1: "FAKE"}
COLORS = {0: "#1f77b4", 1: "#d62728"}


# ---------- 1. sample grid ----------
def sample_grid(X, y, n=8):
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.3))
    for c, ax in zip((0, 1), axes):
        idx = rng.choice(np.flatnonzero(y == c), n * n, replace=False)
        grid = X[idx].reshape(n, n, 32, 32, 3).transpose(0, 2, 1, 3, 4).reshape(n * 32, n * 32, 3)
        ax.imshow(grid, interpolation="nearest")
        ax.set_title(f"{NAMES[c]} (random {n * n}, seed {SEED})")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "sample_grid.png", dpi=150)
    plt.close(fig)


# ---------- 2. class counts ----------
def class_counts(splits):
    stats = {s: {NAMES[c]: int((y == c).sum()) for c in (0, 1)} for s, y in splits.items()}
    fig, ax = plt.subplots(figsize=(6, 4))
    w = 0.38
    xs = np.arange(len(splits))
    for c in (0, 1):
        vals = [stats[s][NAMES[c]] for s in splits]
        bars = ax.bar(xs + (c - 0.5) * w, vals, w, label=NAMES[c], color=COLORS[c])
        ax.bar_label(bars, fmt="%d", fontsize=8)
    ax.set_xticks(xs, list(splits))
    ax.set_ylabel("images")
    ax.set_title("Class distribution per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "class_counts.png", dpi=150)
    plt.close(fig)
    return stats


# ---------- 3. channel mean / std ----------
def channel_stats(X, y):
    out = {}
    for c in (0, 1):
        a = X[y == c].astype(np.float64) / 255.0
        out[NAMES[c]] = {"mean": a.mean((0, 1, 2)).round(4).tolist(),
                         "std": a.std((0, 1, 2)).round(4).tolist()}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    xs = np.arange(3)
    for ax, key in zip(axes, ("mean", "std")):
        for c in (0, 1):
            ax.bar(xs + (c - 0.5) * 0.38, out[NAMES[c]][key], 0.38, label=NAMES[c], color=COLORS[c])
        ax.set_xticks(xs, ["R", "G", "B"])
        ax.set_title(f"Per-channel {key} (train, [0,1])")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "channel_stats.png", dpi=150)
    plt.close(fig)
    return out


# ---------- 4. average spectrum ----------
def log_spectrum(X, batch=5000):
    """Mean over images of log(1+|FFT|) (fftshifted), averaged over channels -> (32,32)."""
    acc = np.zeros((32, 32), np.float64)
    for i in range(0, len(X), batch):
        a = X[i:i + batch].astype(np.float32) / 255.0
        f = np.fft.fftshift(np.fft.fft2(a, axes=(1, 2)), axes=(1, 2))
        acc += np.log1p(np.abs(f)).mean(-1).sum(0)
    return acc / len(X)


def radial_profile(s):
    yy, xx = np.indices(s.shape)
    r = np.hypot(yy - 16, xx - 16).astype(int)
    keep = r <= 16
    return np.bincount(r[keep], s[keep]) / np.bincount(r[keep])


def spectra(X, y):
    S = {c: log_spectrum(X[y == c]) for c in (0, 1)}
    P = {c: radial_profile(S[c]) for c in (0, 1)}
    diff = S[0] - S[1]
    lim = np.abs(diff).max()
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    for c, ax in zip((0, 1), axes[:2]):
        im = ax.imshow(S[c], cmap="viridis")
        ax.set_title(f"Mean log-spectrum {NAMES[c]}")
        fig.colorbar(im, ax=ax, fraction=0.046)
    im = axes[2].imshow(diff, cmap="coolwarm", vmin=-lim, vmax=lim)
    axes[2].set_title("REAL - FAKE")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    for c in (0, 1):
        axes[3].plot(P[c], label=NAMES[c], color=COLORS[c])
    axes[3].set_xlabel("radius (0 = DC, 16 = Nyquist)")
    axes[3].set_ylabel("mean log(1+|F|)")
    axes[3].set_title("Radial profile")
    axes[3].legend()
    fig.tight_layout()
    fig.savefig(OUT / "avg_spectrum.png", dpi=150)
    plt.close(fig)
    return {NAMES[c]: P[c].round(4).tolist() for c in (0, 1)}


# ---------- 5a. raw file format check ----------
def file_format_check(max_per_class=2000):
    """Compare JPEG headers / sizes of raw CIFAKE files per class (train folder)."""
    res = {}
    rng = np.random.default_rng(SEED)
    for label, cls in NAMES.items():
        files = sorted((DATA / "train" / cls).glob("*.jpg"))
        if not files:
            return None
        files = [files[i] for i in sorted(rng.choice(len(files), min(max_per_class, len(files)), replace=False))]
        qt, fmt, sub, size = Counter(), Counter(), Counter(), []
        for p in files:
            size.append(p.stat().st_size)
            with Image.open(p) as im:
                fmt[f"{im.format}/{im.mode}/{im.size[0]}x{im.size[1]}"] += 1
                q = getattr(im, "quantization", None)
                qt[hash(tuple(tuple(v) for _, v in sorted(q.items()))) if q else None] += 1
                try:
                    from PIL import JpegImagePlugin
                    sub[JpegImagePlugin.get_sampling(im)] += 1
                except Exception:
                    sub["?"] += 1
        res[cls] = {"n_checked": len(files),
                    "format_mode_size": dict(fmt),
                    "n_distinct_quant_tables": len(qt),
                    "quant_table_top": [[str(k), v] for k, v in qt.most_common(3)],
                    "chroma_subsampling": {str(k): v for k, v in sub.items()},
                    "file_bytes_mean": round(float(np.mean(size)), 1),
                    "file_bytes_std": round(float(np.std(size)), 1)}
    same_q = res["REAL"]["quant_table_top"][0][0] == res["FAKE"]["quant_table_top"][0][0]
    res["same_dominant_quant_table"] = bool(same_q)
    return res


# ---------- 5b. low-level image statistics + shortcut probe ----------
def lowlevel_features(X, batch=10000):
    """Per image: mean/std per channel (6), laplacian var, high-freq energy ratio,
    8x8 blockiness. Deliberately content-free, so a good score hints at a shortcut."""
    names = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "lap_var", "hf_ratio", "blockiness"]
    out = []
    for i in range(0, len(X), batch):
        a = X[i:i + batch].astype(np.float32) / 255.0
        g = a.mean(-1)
        lap = (-4 * g[:, 1:-1, 1:-1] + g[:, :-2, 1:-1] + g[:, 2:, 1:-1] + g[:, 1:-1, :-2] + g[:, 1:-1, 2:])
        f = np.abs(np.fft.fftshift(np.fft.fft2(g, axes=(1, 2)), axes=(1, 2))) ** 2
        yy, xx = np.indices((32, 32))
        r = np.hypot(yy - 16, xx - 16)
        hf = f[:, r > 8].sum(1) / (f.sum((1, 2)) - f[:, 16, 16] + 1e-9)
        dh = np.abs(np.diff(g, axis=2))  # (N,32,31): boundary between col j and j+1
        dv = np.abs(np.diff(g, axis=1))
        edge_h = dh[:, :, 7::8].mean((1, 2)); all_h = dh.mean((1, 2))
        edge_v = dv[:, 7::8, :].mean((1, 2)); all_v = dv.mean((1, 2))
        block = (edge_h + edge_v) / (all_h + all_v + 1e-9)
        out.append(np.column_stack([a.mean((1, 2)), a.std((1, 2)), lap.var((1, 2)), hf, block]))
    return names, np.concatenate(out)


def shortcut_probe(d):
    names, Ftr = lowlevel_features(d["X_train"])
    _, Fte = lowlevel_features(d["X_test"])
    ytr, yte = d["y_train"], d["y_test"]
    per_feat = {}
    for j, n in enumerate(names):
        per_feat[n] = {"REAL_mean": round(float(Ftr[ytr == 0, j].mean()), 5),
                       "FAKE_mean": round(float(Ftr[ytr == 1, j].mean()), 5),
                       "single_feature_AUC": round(float(max(roc_auc_score(yte, Fte[:, j]),
                                                              1 - roc_auc_score(yte, Fte[:, j]))), 4)}
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Ftr), ytr)
    p = clf.predict_proba(sc.transform(Fte))[:, 1]
    probe = {"features": names,
             "logreg_test_acc": round(float(accuracy_score(yte, p > 0.5)), 4),
             "logreg_test_auc": round(float(roc_auc_score(yte, p)), 4)}
    # feature histograms
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, n in zip(axes, ("lap_var", "hf_ratio", "blockiness")):
        j = names.index(n)
        lo, hi = np.percentile(Ftr[:, j], [0.5, 99.5])
        for c in (0, 1):
            ax.hist(Ftr[ytr == c, j], bins=60, range=(lo, hi), alpha=0.55, label=NAMES[c],
                    color=COLORS[c], density=True)
        ax.set_title(n)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "shortcut_features.png", dpi=150)
    plt.close(fig)
    return per_feat, probe


def main():
    OUT.mkdir(exist_ok=True)
    d = np.load(DATA / "cifake_split.npz")
    Xtr, ytr = d["X_train"], d["y_train"]
    splits = {"train": ytr, "val": d["y_val"], "test": d["y_test"]}
    if "subset20k_idx" in d.files:
        splits["subset20k"] = ytr[d["subset20k_idx"]]

    stats = {"shape": list(Xtr.shape[1:]), "dtype": str(Xtr.dtype)}
    sample_grid(Xtr, ytr)
    stats["class_counts"] = class_counts(splits)
    stats["channel_stats_train"] = channel_stats(Xtr, ytr)
    stats["radial_profile_train"] = spectra(Xtr, ytr)
    stats["raw_file_check"] = file_format_check()
    stats["lowlevel_features"], stats["shortcut_probe"] = shortcut_probe(d)

    (Path(__file__).resolve().parent / "eda_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "radial_profile_train"}, indent=2))


if __name__ == "__main__":
    main()
