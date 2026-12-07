"""Build data/cifake_split.npz from the extracted CIFAKE folders.

Expects data/{train,test}/{REAL,FAKE}/*.jpg (32x32 RGB).
Output keys: X_train, y_train, X_val, y_val, X_test, y_test
  X = uint8 (N,32,32,3), y = int64, 0 = REAL, 1 = FAKE.
Also writes subset20k_idx: 20,000 indices into X_train, stratified, seed 42.
Val = 10% of train, stratified by class, seed 42. Files are read in sorted
order so the result is reproducible.

Usage: python baseline/make_split.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 42
VAL_FRAC = 0.10
SUBSET_N = 20_000
LABELS = {"REAL": 0, "FAKE": 1}


def load_split(split):
    xs, ys = [], []
    for cls, label in LABELS.items():
        files = sorted((DATA / split / cls).glob("*.jpg"))
        assert files, f"no images in {DATA / split / cls}"
        for p in files:
            with Image.open(p) as im:
                a = np.asarray(im.convert("RGB"), dtype=np.uint8)
            assert a.shape == (32, 32, 3), (p, a.shape)
            xs.append(a)
        ys.extend([label] * len(files))
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def stratified_val_indices(y, frac, seed):
    rng = np.random.default_rng(seed)
    val = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = int(round(len(idx) * frac))
        val.append(rng.choice(idx, size=k, replace=False))
    return np.sort(np.concatenate(val))


def stratified_subset_indices(y, n, seed):
    """n indices into y, equal share per class, sorted. Uses its own RNG."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per = n // len(classes)
    sel = [rng.choice(np.flatnonzero(y == c), size=per, replace=False) for c in classes]
    return np.sort(np.concatenate(sel)).astype(np.int64)


def main():
    X, y = load_split("train")
    Xte, yte = load_split("test")

    val_idx = stratified_val_indices(y, VAL_FRAC, SEED)
    mask = np.ones(len(y), dtype=bool)
    mask[val_idx] = False

    y_train = y[mask]
    # indices into X_train (not the raw train folder), 20k, stratified
    subset_idx = stratified_subset_indices(y_train, SUBSET_N, SEED)

    out = DATA / "cifake_split.npz"
    np.savez_compressed(
        out,
        X_train=X[mask], y_train=y_train,
        X_val=X[val_idx], y_val=y[val_idx],
        X_test=Xte, y_test=yte,
        subset20k_idx=subset_idx,
    )

    for name, labels in [("train", y_train), ("val", y[val_idx]), ("test", yte),
                         ("subset20k", y_train[subset_idx])]:
        print(f"{name}: N={len(labels)} REAL={(labels == 0).sum()} FAKE={(labels == 1).sum()}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
