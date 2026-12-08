"""Compare frozen CLIP raw with SVM residual predictions on aligned test rows."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, roc_curve


SETS = ["clean", "jpeg_q90", "jpeg_q70", "jpeg_q50", "blur_s0.5", "blur_s1.0",
        "blur_s1.5", "othergen_a", "othergen_b"]


def read_predictions(path, n):
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    if data.dtype.names != ("idx", "y_true", "y_score") or len(data) != n:
        raise ValueError(f"Unexpected prediction schema or row count: {path}")
    np.testing.assert_array_equal(data["idx"], np.arange(n), err_msg=str(path))
    if not np.isin(data["y_true"], [0, 1]).all() or len(np.unique(data["y_true"])) != 2:
        raise ValueError(f"Invalid labels: {path}")
    score = data["y_score"]
    if not np.isfinite(score).all() or not ((score >= 0) & (score <= 1)).all():
        raise ValueError(f"Invalid scores: {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-results", type=Path, default=Path("results/clip/results"))
    parser.add_argument("--svm-results", type=Path, default=Path("results/svm/results"))
    parser.add_argument("--out", type=Path, default=Path("results/clip/compare"))
    parser.add_argument("--baseline-ref", help="Optional Git commit identifying the baseline inputs")
    args = parser.parse_args()
    paths = {(exp, name): directory / f"{exp}__{name}.csv"
             for exp, directory in [("clip_raw", args.clip_results), ("svm_res", args.svm_results),
                                    ("svm_res_aug", args.svm_results)] for name in SETS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        parser.error("Missing predictions; obtain the SVM results from main or use --svm-results: "
                     + ", ".join(missing))
    rows, predictions, hashes = [], {}, {}
    for name in SETS:
        n = 5000 if name.startswith("othergen_") else 20000
        reference = None
        for exp in ["svm_res", "svm_res_aug", "clip_raw"]:
            path = paths[(exp, name)]
            data = read_predictions(path, n)
            if reference is not None:
                np.testing.assert_array_equal(data["y_true"], reference, err_msg=str(path))
            reference = data["y_true"]
            pred = data["y_score"] >= 0.5
            p, r, f1, _ = precision_recall_fscore_support(reference, pred, average="binary", zero_division=0)
            rows.append(dict(experiment=exp, testset=name, n=n,
                             accuracy=accuracy_score(reference, pred), precision=p, recall=r,
                             f1=f1, auc=roc_auc_score(reference, data["y_score"])))
            predictions[(exp, name)] = data
            hashes[f"{exp}__{name}.csv"] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "svm_vs_clip_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Hold clean-best inputs fixed; include the augmented baseline in the table
    # so a lead over unaugmented SVM under blur is not read as a win over all SVMs.
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, name, title in zip(axes, ["clean", "blur_s1.5", "othergen_a", "othergen_b"],
                               ["Clean", "Blur sigma 1.5", "OtherGen A", "OtherGen B"]):
        for exp, label, color in [("svm_res", "SVM (res)", "#159db5"),
                                   ("clip_raw", "CLIP (raw)", "#8a64d6")]:
            data = predictions[(exp, name)]
            fpr, tpr, _ = roc_curve(data["y_true"], data["y_score"], drop_intermediate=False)
            auc = roc_auc_score(data["y_true"], data["y_score"])
            ax.plot(fpr, tpr, color=color, label=f"{label}: {auc:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=0.8)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=title, xlabel="REAL false-positive rate")
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("FAKE true-positive rate")
    fig.suptitle("SVM residual vs frozen CLIP raw on aligned test images")
    fig.tight_layout()
    fig.savefig(args.out / "roc_svm_vs_clip.png", dpi=180)
    plt.close(fig)
    provenance = dict(positive_class="FAKE", threshold=0.5, baseline_ref=args.baseline_ref,
                      pairing="Exact idx and y_true equality within each test set",
                      comparison="SVM res vs CLIP raw; SVM res_aug included as robustness context",
                      input_sha256=hashes)
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: 9 aligned test sets; 27 metric rows; ROC and provenance saved to {args.out}")


if __name__ == "__main__":
    main()
