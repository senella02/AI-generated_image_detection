# results/

One prediction CSV per experiment and test set, named `<exp>__<testset>.csv`.
SVM predictions are in [`svm/results/`](svm/results/) and ViT predictions are in [`vit/results/`](vit/results/).

Columns: `idx, y_true, y_score`
- `idx`: row index in that test file
- `y_true`: 0 = REAL, 1 = FAKE
- `y_score`: probability the image is FAKE

`<exp>`: `svm_fft`, `svm_res`, `svm_fft_aug`, `svm_res_aug`, `resnet50`, `vit_b16`, `clip_zs`
`<testset>`: `clean`, `jpeg_q90`, `jpeg_q70`, `jpeg_q50`, `blur_s0.5`, `blur_s1.0`, `blur_s1.5`, `othergen_a`, `othergen_b`

Example: `results/resnet50__jpeg_q70.csv`. Record the seed used in your own folder's README or log.

## SVM results

All four RBF SVMs used the same stratified 20,000-image training subset (seed 42). Hyperparameters were selected by validation ROC-AUC. The `_aug` variants used random JPEG compression and Gaussian blur during training. Precision, recall, and F1 use FAKE as the positive class and a probability threshold of 0.5.

### Clean CIFAKE test (20,000 images)

| Variant | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `svm_fft` | 0.8064 | 0.7970 | 0.8221 | 0.8094 | 0.8837 |
| `svm_fft_aug` | 0.7947 | 0.7970 | 0.7910 | 0.7940 | 0.8743 |
| `svm_res` | **0.8203** | 0.8119 | **0.8337** | **0.8226** | **0.8978** |
| `svm_res_aug` | 0.8103 | **0.8168** | 0.7999 | 0.8083 | 0.8878 |

### Robustness and transfer (ROC-AUC)

| Test set | `svm_fft` | `svm_fft_aug` | `svm_res` | `svm_res_aug` |
| --- | ---: | ---: | ---: | ---: |
| JPEG Q90 | 0.8748 | 0.8672 | 0.8952 | 0.8869 |
| JPEG Q70 | 0.8814 | 0.8802 | 0.8973 | 0.8951 |
| JPEG Q50 | 0.7664 | 0.8409 | 0.8489 | 0.8622 |
| Blur σ 0.5 | 0.6255 | 0.7068 | 0.8360 | 0.7688 |
| Blur σ 1.0 | 0.6042 | 0.6818 | 0.4948 | 0.6849 |
| Blur σ 1.5 | 0.4359 | 0.6825 | 0.4813 | 0.6220 |
| `othergen_a` | 0.8388 | 0.8156 | 0.9411 | 0.9269 |
| `othergen_b` | 0.4325 | 0.4078 | 0.5834 | 0.5963 |

- The unaugmented noise-residual SVM had the best clean accuracy (82.03%), F1 (0.8226), and ROC-AUC (0.8978).
- Augmentation improved ROC-AUC for both feature sets at JPEG Q50 and blur σ 1.0 and 1.5. Clean accuracy fell by about one percentage point for each.
- All variants scored lower on `othergen_b` than on `othergen_a`. Set A pairs GenImage fakes with CIFAKE real images, while set B uses GenImage for both classes. The best ROC-AUC fell from 0.9411 on set A to 0.5963 on set B.

See the [training and evaluation logs](../baseline/logs/) for hyperparameters and the full metrics for each test set.
