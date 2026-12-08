"""Seeded, rule-based choice of analysis examples (plan v4 section 5, guards against cherry-picking).

1. Best ResNet condition and best SVM condition on the test set (rule: highest AUC), unless given.
2. Join on idx, threshold 0.5:
     good     = ResNet correct, SVM wrong
     failure  = ResNet wrong and SVM wrong (template slide 10); falls back to "ResNet wrong" if empty
3. np.random.default_rng(seed) draws k candidates per pool; candidate #1 is the default pick.
   You may hand-pick at most one other candidate per pool; record it with --pick-good / --pick-failure.

  python resnet/select_examples.py
  python resnet/select_examples.py --pick-good 3 --pick-failure 1      # choose candidate #3 / #1 by rank
Outputs: resnet/analysis/examples.json, candidates_good.png, candidates_failure.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_DATA, DEFAULT_RESULTS, RESNET_DIR, TESTSETS, load_testset  # noqa: E402

LABEL = {0: "REAL", 1: "FAKE"}


def read_scores(results, exp, ts):
    df = pd.read_csv(results / f"{exp}__{ts}.csv").sort_values("idx").reset_index(drop=True)
    return df


def best_exp(results, prefix, ts):
    from sklearn.metrics import roc_auc_score
    cands = {}
    for path in results.glob(f"{prefix}_*__{ts}.csv"):
        df = pd.read_csv(path)
        cands[path.stem.split("__")[0]] = roc_auc_score(df.y_true, df.y_score)
    if not cands:
        raise SystemExit(f"no {prefix}_*__{ts}.csv in {results}")
    return max(cands, key=cands.get), cands


def contact_sheet(X, rows, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(rows), figsize=(2.2 * len(rows), 2.8), squeeze=False)
    for ax, (rank, r) in zip(axes[0], enumerate(rows, 1)):
        ax.imshow(X[r["idx"]], interpolation="nearest")
        ax.set_title(f"#{rank} idx {r['idx']}\ntrue {LABEL[r['y_true']]}\nResNet {r['dl_score']:.2f} "
                     f"SVM {r['baseline_score']:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title + "   (scores = P(FAKE))", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--testset", default="clean", choices=list(TESTSETS))
    p.add_argument("--dl-exp", default=None, help="default: best resnet50_* by AUC")
    p.add_argument("--baseline-exp", default=None, help="default: best svm_* by AUC")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--pick-good", type=int, default=1, help="rank (1..k) of the chosen good example")
    p.add_argument("--pick-failure", type=int, default=1, help="rank (1..k) of the chosen failure example")
    p.add_argument("--out-dir", type=Path, default=RESNET_DIR / "analysis")
    args = p.parse_args()

    ts = args.testset
    dl_exp, dl_aucs = (args.dl_exp, None) if args.dl_exp else best_exp(args.results, "resnet50", ts)
    base_exp, base_aucs = (args.baseline_exp, None) if args.baseline_exp else best_exp(args.results, "svm", ts)
    dl, base = read_scores(args.results, dl_exp, ts), read_scores(args.results, base_exp, ts)
    if not np.array_equal(dl.y_true, base.y_true):
        raise SystemExit("y_true differs between the two CSVs")
    y = dl.y_true.to_numpy()
    dl_ok = (dl.y_score.to_numpy() >= 0.5).astype(int) == y
    base_ok = (base.y_score.to_numpy() >= 0.5).astype(int) == y

    pools = {"good": np.flatnonzero(dl_ok & ~base_ok)}
    both_wrong = np.flatnonzero(~dl_ok & ~base_ok)
    pools["failure"] = both_wrong if len(both_wrong) else np.flatnonzero(~dl_ok)
    failure_rule = "ResNet wrong AND SVM wrong" if len(both_wrong) else "ResNet wrong (no case where both are wrong)"

    rng = np.random.default_rng(args.seed)
    X, _ = load_testset("raw", ts, args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = {"testset": ts, "dl_exp": dl_exp, "baseline_exp": base_exp, "threshold": 0.5, "seed": args.seed,
           "selection_rule": "best condition per model by AUC on this test set; pools by correctness at 0.5; "
                             f"np.random.default_rng({args.seed}) draws k={args.k} per pool (good first, then failure)",
           "auc_dl_candidates": dl_aucs, "auc_baseline_candidates": base_aucs,
           "pool_sizes": {"dl_right_baseline_wrong": int(len(pools["good"])), "both_wrong": int(len(both_wrong)),
                          "dl_wrong_total": int((~dl_ok).sum()), "baseline_wrong_total": int((~base_ok).sum())},
           "pools": {}}
    for name, pick in (("good", args.pick_good), ("failure", args.pick_failure)):
        pool = pools[name]
        chosen = rng.choice(pool, size=min(args.k, len(pool)), replace=False) if len(pool) else []
        rows = [{"idx": int(i), "y_true": int(y[i]), "dl_score": float(dl.y_score[i]),
                 "baseline_score": float(base.y_score[i])} for i in chosen]
        sel = rows[pick - 1] if rows and 1 <= pick <= len(rows) else None
        out["pools"][name] = {"rule": "ResNet correct AND SVM wrong" if name == "good" else failure_rule,
                              "candidates": rows, "selected_rank": pick, "selected": sel,
                              "hand_picked": pick != 1}
        if rows:
            contact_sheet(X, rows, f"{name}: {out['pools'][name]['rule']}  [{dl_exp} vs {base_exp}, {ts}]",
                          args.out_dir / f"candidates_{name}.png")
        print(f"{name:8s} pool {len(pool):>5}  candidates {[r['idx'] for r in rows]}  selected {sel}")
    (args.out_dir / "examples.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out_dir / 'examples.json'} (dl={dl_exp}, baseline={base_exp})")


if __name__ == "__main__":
    main()
