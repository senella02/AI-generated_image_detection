"""Build data/cifake_split.npz from the extracted CIFAKE folders.

Expects data/{train,test}/{REAL,FAKE}/*.jpg (32x32 RGB).
Output keys: X_train, y_train, X_val, y_val, X_test, y_test
  X = uint8 (N,32,32,3), y = int64, 0 = REAL, 1 = FAKE.
Val = 10% of train, stratified by class, seed 42. Files are read in sorted
order so the result is reproducible.

Usage: python a_baseline/make_split.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 42
VAL_FRAC = 0.10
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


def main():
    X, y = load_split("train")
    Xte, yte = load_split("test")

    val_idx = stratified_val_indices(y, VAL_FRAC, SEED)
    mask = np.ones(len(y), dtype=bool)
    mask[val_idx] = False

    out = DATA / "cifake_split.npz"
    np.savez_compressed(
        out,
        X_train=X[mask], y_train=y[mask],
        X_val=X[val_idx], y_val=y[val_idx],
        X_test=Xte, y_test=yte,
    )

    for name, labels in [("train", y[mask]), ("val", y[val_idx]), ("test", yte)]:
        print(f"{name}: N={len(labels)} REAL={(labels == 0).sum()} FAKE={(labels == 1).sum()}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
