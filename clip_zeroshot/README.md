# CLIP Zero-Shot (Member D)

Run all commands from the repository root using the packages in the team's `requirements.txt`.
The implementation uses OpenCLIP ViT-B/32 with OpenAI pretrained weights, frozen throughout the experiment.

## Workflow

1. Select a prompt pair on raw validation images using `select`.
2. Keep the resulting `prompts.json` and reuse it for evaluation.
3. Evaluate raw, res, and fft inputs on all nine test sets.
4. Share the 27 prediction CSVs with B and retain their JSON metadata for traceability.

## Select prompts once

```powershell
python -m clip_zeroshot.run select
```

The first run downloads pretrained weights to `models/clip_cache` and requires an internet connection.
Prepare `data/cifake_split.npz` with `X_val` and `y_val`. The script evaluates all 10,000 raw validation
images using the three prompt pairs defined in `PAIRS` in `run.py`. It selects the pair with the highest
accuracy at threshold 0.5; ties are resolved by choosing the first pair in the list.

The output, `clip_zeroshot/prompts.json`, records all candidate pairs, validation accuracies, the selected
pair, model identity, SHA256 fingerprints of the weights and dataset, and library versions. The script
stops if the configuration file already exists. Use a separate path with `--config` for a new selection.

Prompt selection uses validation labels and is therefore a validation-based method selection step.
Here, "zero-shot" means that the pretrained CLIP weights remain frozen; no CIFAKE weight training is performed.

## Evaluate all nine test sets

```powershell
python -m clip_zeroshot.run evaluate
```

Prepare these archives in `data/`:

- `cifake_split.npz`
- `test_jpeg_q90.npz`, `test_jpeg_q70.npz`, `test_jpeg_q50.npz`
- `test_blur_s0.5.npz`, `test_blur_s1.0.npz`, `test_blur_s1.5.npz`
- `test_othergen_a.npz`, `test_othergen_b.npz`

Each test split uses `X_test` and `y_test`. Images must be RGB `uint8` arrays with shape `(N, 32, 32, 3)`;
labels are REAL=0 and FAKE=1.

For each image, the script starts from the RGB image in the selected test archive and applies
`fft_image` or `residual_image` when required by the input condition. It then uses the OpenAI checkpoint's
processor: bicubic resize to 224x224, center crop, tensor conversion, and CLIP normalization. The image
passes through the image encoder, while the prompts pass through the text encoder. The resulting
embeddings are unit-normalized, compared using cosine similarity, multiplied by the model's logit scale,
and converted into two-class softmax scores. The FAKE score is stored as `y_score`.

Always start from the images stored in the selected test archive. For example, images in
`test_jpeg_q70.npz` have already undergone JPEG compression; evaluation only adds the raw/res/fft
representation. The res/fft conversion to `uint8` uses the shared functions in `preprocess`, following plan v4.

Outputs are stored in `results/clip/results/`, with names such as `clip_raw__clean.csv`,
`clip_res__clean.csv`, and `clip_fft__clean.csv`, following the same pattern for the other eight test sets.
CSV columns are `idx,y_true,y_score`. The zero-based `idx` follows the row order in the source test archive,
and labels are preserved. Softmax scores describe the match to the selected prompts and are not calibrated
probabilities of image authenticity.

Each CSV has a matching JSON file containing SHA256 fingerprints of the dataset, prompt configuration,
and preprocessing code, together with the image count and library versions. Before evaluation, the script
checks that the weights and CIFAKE split match those used for prompt selection.

After evaluation, validate all 27 CSVs and summarize CLIP metrics with:

```powershell
python -m clip_zeroshot.check_results
```

The validator reads labels from the source archives and checks `idx`, `y_true`, image counts, score ranges,
and SHA256 fingerprints against the data, configuration, and preprocessing code. It writes
`results/clip/metrics.csv`, containing Accuracy, Precision, Recall, F1, ROC-AUC, and TN/FP/FN/TP counts.
FAKE is the positive class, and classification uses threshold 0.5. The validator accepts only full test
results with a configuration selected on all 10,000 validation images.

Create an Accuracy/AUC comparison plot from the validated metrics with
`python -m clip_zeroshot.plot_results`. The output is `results/clip/figs/clip_comparison.png`.

## Run selected evaluations or resume interrupted work

```powershell
python -m clip_zeroshot.run evaluate --sets clean --conditions raw res fft
python -m clip_zeroshot.run evaluate --sets jpeg_q90 jpeg_q70 jpeg_q50 blur_s0.5 blur_s1.0 blur_s1.5 othergen_a othergen_b
```

The script stops if a CSV or JSON already exists for the test-set/input combination it is about to write.
Use `--sets` and `--conditions` to select only the remaining work. When testing a new method, use
`--results` with a separate directory and retain the original configuration for comparison.

## Hardware and smoke checks

Defaults are CPU, four threads, and batch size 16. Adjust these with `--threads` and `--batch-size`.
Use `--device cuda` if the installed PyTorch build supports CUDA. Full evaluation on CPU can take a long time.

D's machine used a separate CUDA runtime in `models/clip_gpu`, with PyTorch `2.6.0+cu124`,
torchvision `0.21.0+cu124`, and the team's other packages. This environment is machine-specific and
Git-ignored. Other users can use their own environment with compatible packages and GPU support.

```powershell
models/clip_gpu/Scripts/python.exe -m clip_zeroshot.run evaluate --device cuda --batch-size 32
```

D selected prompts on the full validation set using CPU and evaluated the test sets using GPU.
The script verifies the weight SHA256 fingerprint before evaluation.

To check the pipeline on a small number of real dataset images, keep the smoke-check configuration and
outputs separate under the Git-ignored `models/` directory:

```powershell
python -m clip_zeroshot.run select --limit 16 --config models/clip_smoke/prompts.json --results models/clip_smoke/results
python -m clip_zeroshot.run evaluate --limit 16 --config models/clip_smoke/prompts.json --results models/clip_smoke/results
```

During prompt selection with `--limit`, the script samples approximately equal numbers from the two classes
using seed 42 and records the selected indices. During evaluation with `--limit`, it uses the first images
in each test archive so that `idx` continues to refer to the original rows.

Limited runs record `smoke_check=true` in their JSON metadata and are intended only to verify the pipeline.
Main results must use every test image and a configuration selected on the complete validation set.
The script separates smoke-check and full-run modes and checks that the configuration matches the mode.

FFT and residual representations may differ substantially from the natural images CLIP was pretrained on.
Upscaling a 32x32 image cannot recover missing original detail. Report the measured results together with
these limitations.

## Results and discussion

Read the full results, SVM comparison, and discussion in
[`results/clip/README.md`](../results/clip/README.md).
Outputs are grouped in the team's results directory. This model directory contains the code, run
instructions, and `prompts.json` used to configure the experiment.

```text
clip_zeroshot/               Code and prompt configuration
results/clip/
  README.md                 Results, discussion, and limitations
  metrics.csv               Metrics for all 27 evaluations
  results/                  27 prediction CSVs + 27 metadata JSONs
  figs/                     raw/res/fft comparison plot
  compare/                  Metrics, ROC curves, and baseline provenance
```

These locations replace the old `results/clip_*__*.csv`, `clip_zeroshot/metrics.csv`, and
`clip_zeroshot/figures/` paths. Prediction CSVs and metadata were moved without changing their values,
columns, filenames, or content SHA256 fingerprints.

Aggregation scripts should read predictions from `results/clip/results/`. Experiment names remain
`clip_raw`, `clip_res`, and `clip_fft`. The version of `resnet/make_tables.py` inspected on main scans
only CSVs directly inside its `--results` directory; it does not search subdirectories. Pass
`--results results/clip/results` to read D's predictions alone. A combined team report must collect
predictions from the model-specific directories.

Once the SVM results from main are available in `results/svm/results/`, regenerate the comparison metrics
and ROC curves with:

```powershell
python -m clip_zeroshot.compare_svm
```

This command checks that `idx` and `y_true` match on every row before comparing CLIP raw with SVM residual.
It also reports the augmented residual SVM as robustness context. Use `--svm-results` to specify another
baseline directory. The command summarizes existing predictions; it does not run inference or train models.
