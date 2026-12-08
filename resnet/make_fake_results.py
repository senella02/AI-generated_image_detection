"""Write synthetic results CSVs for every expected experiment x test set, to develop/test make_tables.py
before real results exist. Labels come from the real test files, scores are random.

  python resnet/make_fake_results.py --out <scratch dir>     # never into results/
  python resnet/make_tables.py --results <scratch dir> --out <scratch dir>/report
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_DATA, DEFAULT_RESULTS, TESTSETS, load_labels  # noqa: E402
from make_tables import REGISTRY  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip", nargs="*", default=["clip_fft"], help="experiments to leave out (to test 'pending')")
    p.add_argument("--with-seeds", action="store_true", help="also write seeds/<exp>_s43/_s44 for *_raw")
    args = p.parse_args()
    if args.out.resolve() == DEFAULT_RESULTS.resolve():
        p.error("refusing to write fake CSVs into the real results/ folder")

    rng = np.random.default_rng(args.seed)
    labels = {ts: load_labels(ts, args.data_dir) for ts in TESTSETS}
    base = {"svm": 0.8, "resnet50": 3.0, "vit_b16": 3.2, "clip": 0.4}
    drop = {"clean": 0, "jpeg_q90": .2, "jpeg_q70": .5, "jpeg_q50": .8, "blur_s0.5": .3, "blur_s1.0": .9,
            "blur_s1.5": 1.4, "othergen_a": 1.6, "othergen_b": 1.9}

    def write(path, y, sep):
        z = sep * (2 * y - 1) + rng.normal(0, 1.5, len(y))
        perm = rng.permutation(len(y))  # shuffled rows: make_tables must handle any row order
        df = pd.DataFrame({"idx": perm, "y_true": y[perm], "y_score": 1 / (1 + np.exp(-z[perm]))})
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, float_format="%.6f")

    n = 0
    for exp, (model, _cond) in REGISTRY.items():
        if exp in args.skip:
            continue
        bonus = rng.uniform(-0.4, 0.4)
        for ts, y in labels.items():
            sep = max(base[model] + bonus - drop[ts] * (0.5 if exp.endswith("aug") else 1), 0.0)
            write(args.out / f"{exp}__{ts}.csv", y, sep)
            n += 1
            if args.with_seeds and exp.endswith("_raw") and model != "clip":
                for s in (43, 44):
                    write(args.out / "seeds" / f"{exp}_s{s}__{ts}.csv", y, sep + rng.normal(0, 0.1))
    print(f"wrote {n} fake CSVs to {args.out}")


if __name__ == "__main__":
    main()
