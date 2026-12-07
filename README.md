# AI-Generated Image Detection (CIFAKE)

Course: 2110431 Introduction to Digital Imaging / 2147329 Digital Image Processing and Vision Systems.
Detect AI-generated (FAKE) vs real (REAL) images on CIFAKE and compare four models.

| Owner | Model | Folder |
|-------|-------|--------|
| A | Baseline: SVM on FFT-spectrum / noise-residual features (+ dataset) | `a_baseline/` |
| B | ResNet-50 (ImageNet pretrained), fine-tuned | `b_resnet/` |
| C | ViT-B/16 (ImageNet pretrained), fine-tuned | `c_vit/` |
| D | CLIP zero-shot (+ preprocessing) | `d_clip/`, `preprocess/` |

## Repo layout

```
data/        A and D put files here; everyone else read-only. See data/README.md
results/     everyone puts the CSV of their own results. See results/README.md
models/      everyone puts their own weights (git-ignored, share via drive)
preprocess/  owned by D (code + README)
a_baseline/  b_resnet/  c_vit/  d_clip/   code of each owner; do not edit others'
```

## Shared contract

**Data files** (`data/*.npz`): `X` is uint8 `(N,32,32,3)`, `y` is 0 = REAL, 1 = FAKE.
`cifake_split.npz` has keys `X_train, y_train, X_val, y_val, X_test, y_test`
(val = 10% of train, stratified, seed 42). Test-only files have `X_test, y_test`.

```python
import numpy as np
d = np.load("data/cifake_split.npz")
X_train, y_train = d["X_train"], d["y_train"]
```

| File | Creator | Content |
|------|---------|---------|
| `cifake_split.npz` | A | train / val / test |
| `test_othergen_a.npz` | A | FAKE from another generator + REAL from CIFAKE test |
| `test_othergen_b.npz` | A | FAKE + REAL both from GenImage |
| `test_jpeg_q{90,70,50}.npz`, `test_blur_s{0.5,1.0,1.5}.npz` | D | degraded CIFAKE test |

**Results**: `results/<exp>__<testset>.csv` with columns `idx, y_true, y_score`
(`y_score` = probability of FAKE, `idx` = row index in that test file).
`<exp>`: `svm_fft, svm_res, resnet50, vit_b16, clip_zs`.
`<testset>`: `clean, jpeg_q90, jpeg_q70, jpeg_q50, blur_s0.5, blur_s1.0, blur_s1.5, othergen_a, othergen_b`.

**Fine-tune protocol (B and C identical)**: 32x32 -> bicubic upsample to 224x224 -> ImageNet mean/std;
1-logit head, BCE loss, AdamW, fine-tune all layers; tune LR on val (log the values tried),
max 5 epochs, early stopping on val loss; seed 42 (final runs 42, 43, 44 if GPU allows);
train on clean train only. CLIP uses its own normalization and is not trained.

**Preprocessing CLI (D)**:
`python preprocess/run.py --method {fft,residual,jpeg,blur} --in data/X.npz --out data/Y.npz [--q 70] [--sigma 1.0]`
and importable: `from preprocess import fft_radial, noise_residual, jpeg, blur`.

## Handoffs

| From | What | To | By |
|------|------|----|----|
| A | `cifake_split.npz` | everyone | day 3 |
| D | FFT + residual functions | A | day 5 |
| D | full `preprocess/` + degraded test files | everyone | end of week 1 |
| A | `test_othergen_a/b.npz` | everyone | end of week 2 |
| A | `results/svm_*.csv` | B, C, D | mid week 3 |
| B, C, D | `results/*.csv` | B (tables) | end of week 3 |

## Setup

```bash
pip install -r requirements.txt
```

Regenerate the split from the raw CIFAKE download (extracted to `data/train`, `data/test`):

```bash
python a_baseline/make_split.py
```
