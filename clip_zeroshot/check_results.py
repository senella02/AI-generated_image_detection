"""Validate full CLIP result files and summarize D's own metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from clip_zeroshot.run import CONDITIONS, SETS, RESULTS_DIR, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--config", type=Path, default=Path("clip_zeroshot/prompts.json"))
    parser.add_argument("--out", type=Path, default=Path("results/clip/metrics.csv"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["smoke_check"] or config["n_val"] != 10000:
        parser.error("Expected prompt selection on full CIFAKE validation")
    config_hash = digest(args.config)
    # Git may check the same source out with LF or CRLF on different machines.
    prep_path = Path(__file__).resolve().parents[1] / "preprocess/__init__.py"
    prep_source = prep_path.read_bytes().replace(b"\r\n", b"\n")
    prep_hashes = {hashlib.sha256(content).hexdigest() for content in
                   (prep_source, prep_source.replace(b"\n", b"\r\n"))}
    rows = []
    for name in SETS:
        source = args.data / ("cifake_split.npz" if name == "clean" else f"test_{name}.npz")
        with np.load(source, allow_pickle=False) as data:
            truth = data["y_test"]
        source_hash = digest(source)
        for condition in CONDITIONS:
            path = args.results / f"clip_{condition}__{name}.csv"
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            assert metadata["smoke_check"] is False and metadata["n"] == len(truth), path
            assert metadata["condition"] == condition, path
            assert metadata["dataset_sha256"] == source_hash, path
            assert metadata["prompt_config_sha256"] == config_hash, path
            assert metadata["preprocessing_sha256"] in prep_hashes, path
            result = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
            assert result.dtype.names == ("idx", "y_true", "y_score"), path
            np.testing.assert_array_equal(result["idx"], np.arange(len(truth)), err_msg=str(path))
            np.testing.assert_array_equal(result["y_true"], truth, err_msg=str(path))
            score = result["y_score"]
            assert np.isfinite(score).all() and np.all((score >= 0) & (score <= 1)), path
            pred = score >= config["threshold"]
            precision, recall, f1, _ = precision_recall_fscore_support(
                truth, pred, average="binary", zero_division=0)
            tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
            rows.append(dict(experiment=f"clip_{condition}", testset=name, n=len(truth),
                             accuracy=accuracy_score(truth, pred), precision=precision,
                             recall=recall, f1=f1, auc=roc_auc_score(truth, score),
                             tn=tn, fp=fp, fn=fn, tp=tp))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS: {len(rows)} full result files. Metrics saved to {args.out}")


if __name__ == "__main__":
    main()
