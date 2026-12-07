# data/

Read-only for model code; only dataset scripts write here.

Format: `X` uint8 `(N,32,32,3)`, `y` 0 = REAL, 1 = FAKE.

| File | Keys | Source |
|------|------|--------|
| `cifake_split.npz` | `X_train, y_train, X_val, y_val, X_test, y_test, subset20k_idx` (indices into `X_train`, 20,000, stratified, seed 42) | `baseline/make_split.py` |
| `test_othergen_a.npz`, `test_othergen_b.npz` | `X_test, y_test` | `baseline/make_othergen.py` (planned) |
| `test_jpeg_q{90,70,50}.npz`, `test_blur_s{0.5,1.0,1.5}.npz` | `X_test, y_test` | `preprocess/run.py` |

Split sizes: train 90,000 / val 10,000 / test 20,000, each balanced REAL/FAKE.

Raw CIFAKE images (`data/train/`, `data/test/`) and `archive.zip` are git-ignored.
