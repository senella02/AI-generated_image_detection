# AI-Generated Image Detection (CIFAKE)

Course: 2110431 Introduction to Digital Imaging / 2147329 Digital Image Processing and Vision Systems.
Detect AI-generated (FAKE) vs real (REAL) images on CIFAKE and compare four models:

| Model | Type | Folder |
|-------|------|--------|
| SVM on FFT / noise-residual features (baseline) | Classical | `baseline/` |
| ResNet-50 (ImageNet pretrained), fine-tuned | Pretrained CNN | `resnet/` |
| ViT-B/16 (ImageNet pretrained), fine-tuned | Pretrained Transformer | `vit/` |
| CLIP | Zero-shot | `clip_zeroshot/` |

## Repo layout

```
data/        .npz datasets (see data/README.md)
results/     one CSV per experiment and test set (see results/README.md)
models/      model weights (git-ignored, share via drive)
preprocess/  FFT, noise residual, JPEG, blur (see preprocess/README.md)
baseline/  resnet/  vit/  clip_zeroshot/   code for each model
```

## Setup

```bash
git clone https://github.com/senella02/AI-generated_image_detection
cd AI-generated_image_detection
pip install -r requirements.txt
```

### Getting the data

The `.npz` files are stored with Git LFS (install once with `brew install git-lfs && git lfs install`):

```bash
git pull
git lfs pull
python -c "import numpy as np; d=np.load('data/cifake_split.npz'); print(d['X_train'].shape)"   # (90000, 32, 32, 3)
```

The raw CIFAKE images (`data/train/`, `data/test/`) are not in git and are not needed to use the `.npz` files.
To rebuild the split from the raw images: `python baseline/make_split.py`.

### Git rules

- Work only in your own folder.
- Add files by name; never `git add .` or `git add data/`.
- Do not commit model weights or raw images.

## Data format

`data/*.npz`: `X` is uint8 `(N,32,32,3)`, `y` is 0 = REAL, 1 = FAKE.
`cifake_split.npz` has keys `X_train, y_train, X_val, y_val, X_test, y_test`
(val = 10% of train, stratified, seed 42). Test-only files have `X_test, y_test`.

```python
import numpy as np
d = np.load("data/cifake_split.npz")
X_train, y_train = d["X_train"], d["y_train"]
```

| File | Content |
|------|---------|
| `cifake_split.npz` | train / val / test |
| `test_othergen_a.npz` | FAKE from another generator + REAL from CIFAKE test |
| `test_othergen_b.npz` | FAKE + REAL both from GenImage |
| `test_jpeg_q{90,70,50}.npz`, `test_blur_s{0.5,1.0,1.5}.npz` | CIFAKE test with JPEG / blur applied |

## Results format

Prediction files are named `<exp>__<testset>.csv` and have columns `idx, y_true, y_score`
(`y_score` = probability of FAKE, `idx` = row index in that test file).
See the [results README](results/README.md) for file locations and the SVM summary.

- `<exp>`: `svm_fft`, `svm_res`, `svm_fft_aug`, `svm_res_aug`, `resnet50`, `vit_b16`, `clip_zs`
- `<testset>`: `clean`, `jpeg_q90`, `jpeg_q70`, `jpeg_q50`, `blur_s0.5`, `blur_s1.0`, `blur_s1.5`, `othergen_a`, `othergen_b`

## Training protocol (ResNet-50 and ViT-B/16)

32x32 -> bicubic upsample to 224x224 -> ImageNet mean/std; 1-logit head, BCE loss, AdamW,
fine-tune all layers; tune learning rate on val (log the values tried); max 5 epochs,
early stopping on val loss; seed 42 (final runs with seeds 42, 43, 44 if GPU allows);
train on clean train only. CLIP uses its own normalization and is not trained.

## Preprocessing

```bash
python preprocess/run.py --method {fft,residual,jpeg,blur} --in data/X.npz --out data/Y.npz [--q 70] [--sigma 1.0]
```

or import: `from preprocess import fft_radial, noise_residual, jpeg, blur`.
