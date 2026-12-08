"""Score every test set with a trained checkpoint and write results/<exp>__<testset>.csv.

CSV columns: idx (row in that test file), y_true (0 REAL / 1 FAKE), y_score (P(FAKE)).
res/fft checkpoints read D's preprocessed copies of each test set from data/prep/ (same rows, same idx).

Examples (repo root):
  python resnet/predict.py --ckpt models/resnet50_raw_full_s42.pt                     # -> results/resnet50_raw__*.csv
  python resnet/predict.py --ckpt models/resnet50_raw_full_s43.pt --exp resnet50_raw_s43 --out-dir results/seeds
  python resnet/predict.py --ckpt models/resnet50_raw_sub20k_s42.pt --exp resnet50_raw_sub20k --out-dir results/extra
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_DATA, DEFAULT_RESULTS, RESNET_DIR, TESTSETS, infer_logits, load_split,  # noqa: E402
                    load_testset, pick_device, quick_metrics, sigmoid)
from model import load_checkpoint  # noqa: E402


def write_scores(path: Path, y, z):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"idx": np.arange(len(y)), "y_true": y, "y_score": sigmoid(z)}).to_csv(
        path, index=False, float_format="%.10g")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--exp", default=None, help="default: resnet50_<cond from checkpoint>")
    p.add_argument("--testsets", nargs="+", default=list(TESTSETS), choices=list(TESTSETS))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default=None)
    p.add_argument("--save-val", action="store_true",
                   help="also write val scores to <val-dir>/<exp>__val.csv (for choosing conditions on val)")
    p.add_argument("--val-dir", type=Path, default=RESNET_DIR / "val_scores")
    p.add_argument("--limit", type=int, default=None, help="first N rows only (smoke tests; CSV will be partial)")
    args = p.parse_args()

    device = pick_device(args.device)
    model, meta = load_checkpoint(args.ckpt, device)
    cond = meta["cond"]
    exp = args.exp or f"resnet50_{cond}"
    print(f"{args.ckpt.name}: cond={cond} epoch={meta.get('epoch')} -> exp '{exp}'")

    jobs = [(ts, *load_testset(cond, ts, args.data_dir)) for ts in args.testsets]
    if args.save_val:
        d = load_split(cond, args.data_dir, keys=("X_val", "y_val"))
        jobs.append(("val", d["X_val"], d["y_val"]))
    for ts, X, y in jobs:
        if args.limit:
            X, y = X[:args.limit], y[:args.limit]
        z = infer_logits(model, X, device, args.batch_size)
        out = (args.val_dir if ts == "val" else args.out_dir) / f"{exp}__{ts}.csv"
        write_scores(out, y, z)
        m = quick_metrics(z, y)
        print(f"  {ts:<11} n={len(y):>5}  acc {m['acc']:.4f}  auc {m['auc']:.4f}  -> {out}", flush=True)


if __name__ == "__main__":
    main()
