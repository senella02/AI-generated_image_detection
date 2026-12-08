# CLIP zero-shot results and discussion (Member D)

This is the canonical result folder for D. Code and setup instructions are in
[`../../clip_zeroshot/README.md`](../../clip_zeroshot/README.md).
These are the existing completed experiments, reorganized without retraining or changing scores.

## Files

- [`results/`](results/): 27 prediction CSVs and their 27 JSON metadata files.
- [`metrics.csv`](metrics.csv): Accuracy, Precision, Recall, F1, ROC-AUC and TN/FP/FN/TP for all 27 evaluations.
- [`figs/clip_comparison.png`](figs/clip_comparison.png): Accuracy and AUC for all three inputs and nine test sets.
- [`compare/svm_vs_clip_metrics.csv`](compare/svm_vs_clip_metrics.csv): metrics for CLIP raw, SVM residual, and augmented SVM residual on nine aligned test sets.
- [`compare/roc_svm_vs_clip.png`](compare/roc_svm_vs_clip.png): full-score ROC curves for clean, strong blur and OtherGen A/B.
- [`compare/provenance.json`](compare/provenance.json): baseline source ref and SHA256 hashes of comparison inputs.

CSV columns remain `idx,y_true,y_score`. `idx` is the row in the corresponding test archive;
REAL=0, FAKE=1. For CLIP, `y_score` is the two-prompt softmax score for FAKE, not a calibrated
probability of image authenticity. Classification uses `y_score >= 0.5`; FAKE is the positive class.

## Experimental setup

- Frozen OpenAI CLIP ViT-B/32; no CIFAKE weight training and no fitted fake-image classification head.
- Three prompt pairs were compared on all 10,000 raw validation images. Accuracies were
  50.24%, 50.01%, and 54.47%. The selected pair was REAL: `a natural photograph of an object`;
  FAKE: `a synthetic image of an object`.
- The same selected pair and threshold 0.5 were used for every input and test set. There was no
  test-set prompt selection, threshold tuning, or augmentation training condition for CLIP.
- Three representations (raw/res/fft) x nine test sets = 27 full evaluations, totaling 450,000 predictions.
  Each clean/JPEG/blur set has 20,000 images; each OtherGen set has 5,000, balanced by class.
- Degradation is applied at source resolution, then the selected representation, then CLIP's
  resize/normalization. Expanding 32x32 to 224x224 cannot restore missing original detail.
- Shared split seed: 42. The frozen evaluation itself does not select a new training subset.
  Prompt configuration is retained in [`prompts.json`](../../clip_zeroshot/prompts.json);
  each result JSON records the data/config/preprocessing hashes and evaluation library versions.

## Clean CIFAKE: results and discussion

Metrics are proportions in [0, 1]. Values below are rounded for display; CSVs retain full precision.

| Input | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| clip_raw | 0.5436 | 0.7167 | 0.1442 | 0.2401 | 0.6018 |
| clip_res | 0.5000 | 0.5000 | 0.9999 | 0.6666 | 0.5878 |
| clip_fft | 0.4998 | 0.4999 | 0.9994 | 0.6664 | 0.4334 |

Raw gives the highest clean accuracy and AUC among the three CLIP inputs. However, its accuracy
of 54.36% hides a strong tendency to predict REAL at the fixed threshold. Of 10,000 FAKE images,
only 1,442 are detected and 8,558 are missed (FAKE recall 14.42%). Of 10,000 REAL images,
9,430 are correct and 570 are false alarms. The correct conclusion is limited detection ability,
even though raw performs better than res/fft in this setup.

Residual and FFT instead predict almost every clean image as FAKE: residual has 10,000 false
positives and 9,999 true positives; FFT has 9,999 false positives and 9,994 true positives.
Their approximately 1.0 recall and 0.67 F1 do not imply useful detection, because specificity is
nearly zero. Their approximately 50% accuracy results from the balanced classes.

Residual/FFT images differ substantially from natural photographs. This is a plausible reason
the text-image matching setup works poorly on them, but these experiments do not isolate that
cause. An FFT AUC below 0.5 is reported as measured; scores were not reversed after seeing test results.

## JPEG, blur and transfer: all CLIP AUCs

| Test set | raw | res | fft |
| --- | ---: | ---: | ---: |
| clean | 0.6018 | 0.5878 | 0.4334 |
| jpeg_q90 | 0.5847 | 0.5715 | 0.4384 |
| jpeg_q70 | 0.5896 | 0.5803 | 0.4360 |
| jpeg_q50 | 0.5493 | 0.5600 | 0.4365 |
| blur_s0.5 | 0.6081 | 0.5459 | 0.4801 |
| blur_s1.0 | 0.6005 | 0.6002 | 0.5111 |
| blur_s1.5 | 0.5620 | 0.5384 | 0.5318 |
| othergen_a | 0.8350 | 0.4627 | 0.3855 |
| othergen_b | 0.5188 | 0.3972 | 0.5127 |

For raw input, JPEG Q50 lowers AUC from 0.6018 to 0.5493, and blur sigma 1.5 lowers it to 0.5620.
The small rise to 0.6081 under blur sigma 0.5 does not establish a reliable improvement:
we have no confidence intervals or repeated independent evaluation sets. Most CIFAKE AUCs
remain near 0.5-0.6. A small drop from an already weak clean result is not evidence of strong robustness.

Residual/FFT do not provide a consistent improvement across test sets. For example, under JPEG Q50
residual AUC is slightly higher than raw, but raw is best on clean and both OtherGen sets.
We retain all 27 results instead of choosing a different representation after inspecting each test set.

## Comparison with the SVM baseline

We compare SVM residual and CLIP raw, holding each model's best clean-AUC input fixed across test sets.
The augmented residual SVM is also shown to put blur results in context. Rows and labels match
exactly within every compared test set; all ROC score points are used, without downsampling.

| Test set | SVM res AUC | SVM res_aug AUC | CLIP raw AUC |
| --- | ---: | ---: | ---: |
| clean | 0.8978 | 0.8878 | 0.6018 |
| jpeg_q90 | 0.8952 | 0.8869 | 0.5847 |
| jpeg_q70 | 0.8973 | 0.8951 | 0.5896 |
| jpeg_q50 | 0.8489 | 0.8622 | 0.5493 |
| blur_s0.5 | 0.8360 | 0.7688 | 0.6081 |
| blur_s1.0 | 0.4948 | 0.6849 | 0.6005 |
| blur_s1.5 | 0.4813 | 0.6220 | 0.5620 |
| othergen_a | 0.9411 | 0.9269 | 0.8350 |
| othergen_b | 0.5834 | 0.5961 | 0.5188 |

- On clean, SVM residual substantially outperforms CLIP raw: AUC 0.8978 vs 0.6018,
  accuracy 82.03% vs 54.36%, and FAKE recall 83.37% vs 14.42%.
- Under strong blur (sigma 1.5), CLIP raw has higher AUC than unaugmented SVM residual
  (0.5620 vs 0.4813), but both are weak. Augmented SVM residual reaches 0.6220, above CLIP.
  Therefore this is not evidence that CLIP beats all SVM variants or is a strong blur detector.
- SVM residual has higher AUC on OtherGen A and B (0.9411/0.5834 vs 0.8350/0.5188).
  The B results show that both methods still struggle after the REAL source also changes.
- SVM is fitted on a labeled 20,000-image training subset, while CLIP has no CIFAKE weight training.
  This compares the complete methods used in the project; it is not a matched-training-budget
  comparison or proof that one architecture is inherently superior.

Baseline CSVs were read from [main at `2580a3c`](https://github.com/senella02/AI-generated_image_detection/tree/2580a3cf41b4dcae0ff743de6a4f2b0ab3034f2b/results/svm/results).
The exact ref and file hashes are recorded in the comparison provenance. Peer prediction files were not edited.

## Why OtherGen A looks better than OtherGen B

For CLIP raw, A has accuracy 75.12% and AUC 0.8350; B has accuracy 51.42% and AUC 0.5188.
The two sets contain the same FAKE images, and FAKE recall is identical at 55.96%
(1,399/2,500). Their REAL sources differ: false positives rise from 143/2,500 in A to
1,328/2,500 in B (false-positive rates 5.72% and 53.12%). Thus the A/B metric gap comes from
the changed REAL examples in this experiment, not improved recognition of different FAKE images.
The stronger A result alone is insufficient evidence of a universal fake-image cue.

## Scope, limitations and next steps

This frozen, prompt-only setup is not a reliable standalone detector on CIFAKE. The conclusion
applies to this checkpoint, the three prompt candidates, shared prompt selection rule and threshold;
it does not imply all CLIP-based detectors fail. Feature-based methods that fit a classifier are a
different experiment. In particular, Ojha et al. (CVPR 2023) evaluates CLIP-feature detectors,
not this exact two-text-prompt implementation.

Main limitations are low source resolution, only three candidate pairs selected on raw validation,
uncalibrated scores, a fixed threshold, source-dependent OtherGen results, and no uncertainty estimates.
Residual responses also contain image edges; they should not be interpreted as isolated generator noise.
The tests do not establish whether particular generators were absent from CLIP's original pretraining data.

Future experiments could broaden prompt candidates or fit a CLIP-feature classifier, with selection
and calibration confined to training/validation and a new untouched test set for final evaluation.
These are proposed extensions, not runs included in the submitted results. Existing predictions and
metadata remain unchanged; any new run should use a separate result directory and prompt config.

## Reproduce the summaries (from the repo root)

```powershell
python -m clip_zeroshot.check_results
python -m clip_zeroshot.plot_results
python -m clip_zeroshot.compare_svm
```

The first command requires the nine original test archives in `data/`. The comparison command
requires SVM CSVs from main in `results/svm/results/`; use `--svm-results` for another location.
These commands validate or summarize existing scores; they do not rerun CLIP inference.
