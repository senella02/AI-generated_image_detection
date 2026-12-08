"""Learning-rate sweep on val (protocol: tune LR on val and log every value tried).

For each condition x LR: train a short run (default 2 epochs on subset20k), record the best val loss.
Rows are appended to resnet/lr_sweep.csv; rows already there are skipped, so the sweep can be
resumed after a Colab disconnect. The LR with the lowest val loss per condition goes to
resnet/lr_choice.json.

  python resnet/lr_sweep.py                                   # 4 conds x {3e-5, 1e-4, 3e-4}
  python resnet/lr_sweep.py --conds raw --lrs 1e-4 3e-4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402
from common import CONDS, DEFAULT_DATA, RESNET_DIR  # noqa: E402

KEY = ["cond", "lr", "epochs", "train_set", "seed"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conds", nargs="+", default=list(CONDS), choices=CONDS)
    p.add_argument("--lrs", nargs="+", type=float, default=[3e-5, 1e-4, 3e-4])
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--train-set", choices=["full", "sub20k"], default="sub20k")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-csv", type=Path, default=RESNET_DIR / "lr_sweep.csv")
    p.add_argument("--choice-json", type=Path, default=RESNET_DIR / "lr_choice.json")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--log-dir", type=Path, default=RESNET_DIR / "logs" / "sweep")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="extra args passed to train.py, e.g. --extra --batch-size 64 --num-workers 0")
    args = p.parse_args()

    done = pd.read_csv(args.out_csv) if args.out_csv.exists() else pd.DataFrame(columns=KEY)
    for cond in args.conds:
        for lr in args.lrs:
            row_key = {"cond": cond, "lr": lr, "epochs": args.epochs, "train_set": args.train_set, "seed": args.seed}
            if len(done) and ((done[KEY] == pd.Series(row_key)).all(axis=1)).any():
                print(f"skip {cond} lr={lr:g} (already in {args.out_csv.name})")
                continue
            argv = ["--cond", cond, "--lr", str(lr), "--epochs", str(args.epochs), "--patience", "99",
                    "--train-set", args.train_set, "--seed", str(args.seed), "--data-dir", str(args.data_dir),
                    "--log-dir", str(args.log_dir), "--run-name", f"sweep_{cond}_lr{lr:g}_{args.train_set}",
                    "--no-save", *args.extra]
            t0 = time.time()
            best = train.run(train.build_parser().parse_args(argv))
            row = row_key | {"best_epoch": best["epoch"], "val_loss": best["val_loss"], "val_acc": best["val_acc"],
                             "val_auc": best["val_auc"], "minutes": (time.time() - t0) / 60}
            done = pd.DataFrame([row]) if done.empty else pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            done.to_csv(args.out_csv, index=False)

    done["val_loss"] = done["val_loss"].astype(float)
    choice = {c: float(g.loc[g["val_loss"].idxmin(), "lr"]) for c, g in done.groupby("cond")}
    args.choice_json.write_text(json.dumps(choice, indent=2))
    print(done.sort_values(["cond", "lr"]).to_string(index=False))
    print(f"chosen LR per condition (lowest val loss): {choice} -> {args.choice_json}")


if __name__ == "__main__":
    main()
