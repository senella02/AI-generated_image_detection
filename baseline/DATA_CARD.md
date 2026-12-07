# Data card: CIFAKE (as used in this project)

All numbers come from `baseline/eda.py` (`baseline/eda_stats.json`, figures in `baseline/figures/`). Re-run `python baseline/eda.py` to reproduce.

## Overview
| | |
|---|---|
| Source | CIFAKE (Bird & Lotfi, IEEE Access 2024, arXiv 2303.14126) |
| REAL | 60,000 images from CIFAR-10 |
| FAKE | 60,000 images generated with Stable Diffusion 1.4, prompted with the CIFAR-10 class names, then downsampled to 32×32 |
| Size / format | 32×32 RGB, stored as JPEG in the original release, loaded here as `uint8 (N,32,32,3)` |
| Labels | 0 = REAL, 1 = FAKE |
| Classes inside each label | 10 CIFAR-10 object classes (airplane, car, bird, cat, deer, dog, frog, horse, ship, truck) |

## Splits (`data/cifake_split.npz`, built by `baseline/make_split.py`, seed 42)
| Split | N | REAL | FAKE |
|---|---|---|---|
| train | 90,000 | 45,000 | 45,000 |
| val (10% of original train, stratified) | 10,000 | 5,000 | 5,000 |
| test (original CIFAKE test) | 20,000 | 10,000 | 10,000 |
| `subset20k_idx` (indices into `X_train`, stratified) | 20,000 | 10,000 | 10,000 |

Figure: `figures/class_counts.png`. Perfectly balanced, so accuracy is a fair headline metric (chance = 50%).

## Samples
`figures/sample_grid.png` (64 random per class, seed 42). FAKE images look cleaner and more object-centred, with shallow depth of field and smooth backgrounds. REAL CIFAR-10 images are more cluttered and lower quality.

## Pixel statistics (train, scale [0,1])
| | mean R,G,B | std R,G,B |
|---|---|---|
| REAL | 0.491, 0.482, 0.446 | 0.245, 0.243, 0.261 |
| FAKE | 0.453, 0.444, 0.389 | 0.228, 0.230, 0.268 |

FAKE is darker and less blue overall (`figures/channel_stats.png`). This is a content/colour bias, not a generator artifact.

## Average spectrum (`figures/avg_spectrum.png`)
Mean of log(1+|FFT|) per class, fftshifted. Both classes have the usual 1/f falloff and are close. FAKE has slightly more energy at high radius (about +0.1 log units near Nyquist). REAL has slightly more energy in a horizontal band through the centre (vertical frequency near 0). The differences are small, so frequency features alone may give only a modest signal at 32×32. This is a hypothesis to test, not a conclusion.

## Shortcut check: did REAL and FAKE go through different processing?
**File format (2,000 random train files per class):**
- Every checked file is JPEG / RGB / 32×32 in both classes.
- Both classes use **one identical quantization table** (same JPEG quality) and the same chroma subsampling.
- Mean file size is similar (REAL 920 B, FAKE 925 B).
- So there is no difference in JPEG settings that a model could exploit. Filenames differ (`0000 (n).jpg` vs `1000 (n).jpg`), but they are not used as input.

**Content-free low-level features** (mean/std per channel, Laplacian variance, high-frequency energy ratio, 8×8 blockiness), evaluated on test:

| Feature | REAL mean | FAKE mean | single-feature AUC |
|---|---|---|---|
| Laplacian variance (sharpness) | 0.036 | 0.059 | 0.724 |
| HF energy ratio | 0.087 | 0.114 | 0.659 |
| mean B | 0.446 | 0.389 | 0.617 |
| mean G | 0.482 | 0.444 | 0.607 |
| mean R | 0.491 | 0.453 | 0.606 |
| std R / G / B | – | – | 0.54 / 0.54 / 0.52 |
| 8×8 blockiness | 1.134 | 1.161 | 0.533 |

A logistic regression on these 9 numbers (no pixels, no content) reaches **70.6% test accuracy, AUC 0.776**.

Interpretation:
- Chance is 50%, so FAKE images differ from REAL in simple global statistics. FAKE images are sharper (more high-frequency content), darker and less blue.
- This is a real property of the dataset, so some model accuracy can come from these cues rather than from fine generator fingerprints.
- It is not a JPEG-pipeline shortcut: the compression settings are identical (above), and the 8×8 blockiness feature is near chance.
- Models that score close to 70% may just be using these global cues. Gains above that are the part that needs a better explanation.
- Table 3 (other-generator tests) is the check for whether a model learned "SD 1.4 style" instead of "AI image".

## Limitations
- 32×32 only. Frequency artifacts of high-resolution generators are mostly gone, and pretrained models need upsampling to 224×224.
- A single generator (SD 1.4) and a single real source (CIFAR-10), so generalization has to be tested on other data (`test_othergen_a/b.npz`, planned).
- FAKE images were downsampled by the dataset authors with an unknown method. Our other-generator sets use our own downsampling and may differ, which is why `othergen_a` and `othergen_b` should be compared with each other.
- The REAL class comes from CIFAR-10, which has already been downsampled and JPEG-compressed in its own history, in a different way than SD output.
