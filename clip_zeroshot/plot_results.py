"""Plot D's validated metrics for raw, residual and FFT inputs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("clip_zeroshot/metrics.csv"))
    parser.add_argument("--out", type=Path, default=Path("clip_zeroshot/figures/clip_comparison.png"))
    args = parser.parse_args()
    with args.metrics.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    sets = ["clean", "jpeg_q90", "jpeg_q70", "jpeg_q50", "blur_s0.5", "blur_s1.0",
            "blur_s1.5", "othergen_a", "othergen_b"]
    labels = ["Clean", "JPEG 90", "JPEG 70", "JPEG 50", "Blur 0.5", "Blur 1.0",
              "Blur 1.5", "OtherGen A", "OtherGen B"]
    lookup = {(row["experiment"], row["testset"]): row for row in rows}
    if len(lookup) != 27 or len(rows) != 27:
        parser.error("Expected 27 validated metric rows")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    xpos = np.arange(len(sets))
    for ax, metric in zip(axes, ["accuracy", "auc"]):
        for j, (condition, color) in enumerate([("raw", "#2378A8"), ("res", "#BD633A"), ("fft", "#735A9B")]):
            values = [float(lookup[(f"clip_{condition}", name)][metric]) for name in sets]
            ax.bar(xpos + (j - 1) * 0.24, values, width=0.24, label=condition, color=color)
        ax.axhline(0.5, linestyle="--", color="#555555", linewidth=1)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy" if metric == "accuracy" else "ROC AUC")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].legend(title="Input", ncol=3, loc="upper right")
    axes[0].set_title("CLIP ViT-B/32 (OpenAI) with one validation-selected prompt pair")
    axes[1].set_xticks(xpos, labels, rotation=25, ha="right")
    fig.text(0.01, 0.01, "Accuracy uses threshold 0.5. Dashed line marks 0.5. Test-set sizes differ.", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180)
    plt.close(fig)
    print(args.out)


if __name__ == "__main__":
    main()
