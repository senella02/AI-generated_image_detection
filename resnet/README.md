# resnet/: Member B (ResNet-50 fine-tune + team results tables)

Plan: [`MEMBER_B_PLAN.md`](../MEMBER_B_PLAN.md). Protocol: plan v4 section 3.4. Run every command from the repo root.

## Files
| File | What it does | Needs GPU? |
|---|---|---|
| `common.py` | paths, test-set map, data loading, `gpu_preprocess` (bicubic 32→224 + ImageNet norm), metrics | – |
| `model.py` | torchvision ResNet-50 (`IMAGENET1K_V2`), `fc` replaced by `Linear(2048, 1)` | – |
| `prepare_prep.py` | runs D's CLI to build `data/prep/{fft,residual}__*.npz` (18 files) and verifies them | no (about 5 min) |
| `train.py` | fine-tune one condition: AdamW, BCEWithLogits, cosine LR, AMP, ≤5 epochs, early stop on val loss, resumable | **yes** |
| `lr_sweep.py` | LR grid × conditions on subset20k → `lr_sweep.csv`, `lr_choice.json` | **yes** |
| `predict.py` | checkpoint → `results/resnet50_<cond>__<testset>.csv` for the 9 test sets | yes (CPU works but is slow) |
| `colab_train.ipynb` | Colab driver for sweep → training → predictions → tables | **yes** |
| `make_tables.py` | all teams' CSVs → validation, Tables 1–3, confusion matrices, ROC, plots in `report/` | no |
| `make_fake_results.py` | synthetic CSVs to test `make_tables.py` before real results exist | no |
| `select_examples.py` | seeded choice of 1 good + 1 failure example vs the best SVM → `analysis/` | no |
| `gradcam.py` | Grad-CAM (layer4 7×7, layer3 14×14) for the chosen examples → `analysis/` | no |

## Workflow
1. **Local:** `python resnet/prepare_prep.py` (already done on B's laptop; `data/prep/` is about 830 MB and must **not** be committed).
2. **Upload** `data/` (with `data/prep/`) to `MyDrive/cifake/data/` and `preprocess/` + `resnet/` to `MyDrive/cifake/code/`.
3. **Colab, part 1 (GPU):** open `resnet/colab_train.ipynb` and run steps 0–5 (sweep → training → predictions).
   Outputs go to `MyDrive/cifake/member_b/`.
4. **Colab, part 2 (after A's SVM CSVs exist; GPU optional):** put teammates' CSVs in `MyDrive/cifake/team_results/`
   (or set `TEAM_SOURCE = "git"`), then run steps 6–9: team tables, example selection, Grad-CAM, zip download.
5. **Local:** unzip the outputs into the repo (table in the notebook's last cell) and commit them. Weights stay on Drive.

The analysis scripts also run on a laptop CPU if needed:
```
python resnet/make_tables.py --bootstrap 1000
python resnet/select_examples.py
python resnet/gradcam.py --ckpt models/resnet50_<cond>_<train set>_s42.pt
```

Naming: checkpoints `models/resnet50_<cond>_<full|sub20k>_s<seed>.pt`; main CSVs `results/resnet50_<cond>__<testset>.csv`
(seed 42); extra seeds `results/seeds/resnet50_raw_s<seed>__<testset>.csv`; raw-on-subset20k control
`results/extra/resnet50_raw_sub20k__<testset>.csv`.

CPU smoke test (no download, about 1 min):
```
python resnet/train.py --cond aug --lr 1e-4 --weights none --train-set sub20k --limit-train 64 --limit-val 64 \
    --epochs 1 --batch-size 16 --max-steps 3 --num-workers 0 --no-save
```

## Settings to agree with C (defaults used here)
| Setting | Value |
|---|---|
| resize | `F.interpolate(mode="bicubic", align_corners=False)` on GPU, clamp to [0,1], ImageNet mean/std |
| optimizer | AdamW, weight_decay 0.05, batch 128, cosine LR over planned steps, AMP fp16 |
| epochs / early stop | max 5, patience 2 on val loss, keep best-val-loss checkpoint |
| training set | `raw` = full 90k; `aug`/`res`/`fft` = `subset20k_idx` (budget mode) |
| aug | `RandomJpegBlur()` from `preprocess` (JPEG q 50–95 with p=0.5, blur σ 0–1.5 with p=0.5), train only |
| extra-seed CSVs | `results/seeds/<exp>_s<seed>__<testset>.csv` |

## Run log (fill in after Colab)
| Item | Value |
|---|---|
| GPU / torch / torchvision / Pillow | |
| Throughput (img/s, raw, batch 128) | |
| Budget mode (yes/no, agreed with C) | |
| LR grid tried | 3e-5, 1e-4, 3e-4 (2 epochs, subset20k), see `lr_sweep.csv` |
| Chosen LR raw / aug / res / fft | |
| Best epoch + val loss raw / aug / res / fft | |
| Seeds run for raw | 42 (+43, 44?) |
