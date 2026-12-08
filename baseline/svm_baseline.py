"""SVM baseline on FFT radial profiles and noise-residual statistics.

Member A, plan v4. Each experiment is:

  RGB uint8 image
    -> fft_radial (23,) or residual_stats (9,)
    -> StandardScaler fit on the training features
    -> SVM
    -> logistic sigmoid fit on validation decision scores
    -> P(FAKE)

The default model is an RBF SVC (kernel, C, gamma) trained on
subset20k_idx: 20,000 stratified training images, seed 42. Validation
(10,000) and every test set are used in full. Pass --linear to fit
LinearSVC on all 90,000 training images instead; that model has C and
no gamma.

C and gamma are chosen by validation ROC-AUC of decision_function.
Equal scores keep the smaller C, then the smaller gamma. The search
grid is C in {0.1, 1, 10, 100} and, for RBF, gamma in
{scale, 0.01, 0.1, 1}. Pass both --C and --gamma (or --C with
--linear) to fit one setting and skip the grid.

Aug experiments apply RandomJpegBlur to training images only, with
Python's random seeded to 42, in stored row order, before the feature
function. Validation and test images are read as stored. JPEG and blur
tests are data/test_jpeg_*.npz and data/test_blur_*.npz. fft_radial and
residual_stats compute the transform themselves, so this script reads
those RGB files and does not use data/prep.

Outputs:
  models/<exp>.joblib
  baseline/logs/<exp>_train.json
  baseline/logs/<exp>_eval.json
  results/svm/results/<exp>__<testset>.csv    columns idx, y_true, y_score

Usage (from the repo root):
  python baseline/svm_baseline.py train --exp all
  python baseline/svm_baseline.py eval --exp all
  python baseline/svm_baseline.py run --exp svm_fft
  python baseline/svm_baseline.py train --exp svm_res --linear
  python baseline/svm_baseline.py train --exp svm_fft --C 1 --gamma scale
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocess import RandomJpegBlur, fft_radial, residual_stats

DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "svm" / "results"
CACHE = Path(__file__).resolve().parent / "cache"
LOGS = Path(__file__).resolve().parent / "logs"
SPLIT = DATA / "cifake_split.npz"
SEED = 42
C_GRID = (0.1, 1.0, 10.0, 100.0)
GAMMA_GRID = ("scale", 0.01, 0.1, 1.0)

EXPERIMENTS = {
    "svm_fft": {"fn": fft_radial, "aug": False, "dim": 23},
    "svm_res": {"fn": residual_stats, "aug": False, "dim": 9},
    "svm_fft_aug": {"fn": fft_radial, "aug": True, "dim": 23},
    "svm_res_aug": {"fn": residual_stats, "aug": True, "dim": 9},
}
TESTSETS = (
    "clean",
    "jpeg_q90", "jpeg_q70", "jpeg_q50",
    "blur_s0.5", "blur_s1.0", "blur_s1.5",
    "othergen_a", "othergen_b",
)


def preprocess_stamp():
    source = ROOT / "preprocess" / "__init__.py"
    return hashlib.sha256(source.read_bytes()).hexdigest()[:16]


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def load_arrays(path, keys):
    if not path.exists():
        raise SystemExit(f"missing {path}")
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in keys if key not in data.files]
        if missing:
            raise SystemExit(f"{path} missing {missing}")
        return {key: np.array(data[key]) for key in keys}


def check_images(images, name):
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise SystemExit(f"{name}: expected uint8 (N,32,32,3), got {images.dtype} {images.shape}")


def check_labels(labels, name):
    if labels.ndim != 1 or np.setdiff1d(labels, [0, 1]).size:
        raise SystemExit(f"{name}: labels must be 0 (REAL) or 1 (FAKE)")


def class_counts(labels):
    return {"REAL": int((labels == 0).sum()), "FAKE": int((labels == 1).sum()), "N": int(len(labels))}


def test_path(name):
    if name == "clean":
        return SPLIT
    return DATA / f"test_{name}.npz"


def content_stamp(images):
    """Fingerprint the loaded arrays so a rebuilt split cannot reuse features."""
    total = 0
    for start in range(0, len(images), 512):
        total += int(images[start:start + 512].sum(dtype=np.uint64))
    digest = hashlib.sha256(str((tuple(images.shape), total)).encode())
    return digest.hexdigest()[:16]


def extract_features(images, fn, dim, aug, desc):
    """One feature row per image. Augmentation is the training path only."""
    transform = None
    if aug:
        random.seed(SEED)
        transform = RandomJpegBlur()
    rows = np.empty((len(images), dim), dtype=np.float32)
    for i, image in enumerate(tqdm(images, desc=desc, leave=False)):
        if transform is not None:
            image = transform(image)
        rows[i] = fn(image)
    return rows


def cached_features(key, images, fn, dim, aug, desc):
    CACHE.mkdir(parents=True, exist_ok=True)
    npy = CACHE / f"{key}.npy"
    meta_path = CACHE / f"{key}.json"
    meta = {
        "key": key,
        "preprocess": preprocess_stamp(),
        "content": content_stamp(images),
        "fn": fn.__name__,
        "n": int(len(images)),
        "dim": int(dim),
        "aug": bool(aug),
        "seed": SEED if aug else None,
    }
    if npy.exists() and meta_path.exists():
        try:
            old = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            old = None
        if old == meta:
            cached = np.load(npy, allow_pickle=False)
            if cached.shape == (len(images), dim):
                print(f"cache {npy.name}", flush=True)
                return cached
    features = extract_features(images, fn, dim, aug, desc)
    np.save(npy, features)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return features


def training_set(pack, linear):
    if linear:
        return pack["X_train"], pack["y_train"], "full"
    idx = np.asarray(pack["subset20k_idx"], dtype=np.int64)
    if idx.ndim != 1 or len(np.unique(idx)) != len(idx):
        raise SystemExit("subset20k_idx must be unique indices")
    if idx.min() < 0 or idx.max() >= len(pack["X_train"]):
        raise SystemExit("subset20k_idx is outside X_train")
    return pack["X_train"][idx], pack["y_train"][idx], "subset20k_idx"


def make_estimator(params, linear):
    if linear:
        return LinearSVC(C=params["C"], dual=False, max_iter=10000, random_state=SEED)
    return SVC(
        kernel="rbf",
        C=params["C"],
        gamma=params["gamma"],
        probability=False,
        cache_size=512,
        random_state=SEED,
    )


def fake_scores(clf, features):
    """Signed distance for FAKE. classes_[1] is the positive label."""
    scores = np.asarray(clf.decision_function(features), dtype=np.float64).reshape(-1)
    if int(clf.classes_[1]) != 1:
        scores = -scores
    return scores


def fit_calibrator(scores, labels):
    # Large C is a nearly unregularized sigmoid from decision score to P(FAKE).
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=SEED)
    calibrator.fit(scores.reshape(-1, 1), labels)
    return calibrator


def probabilities(calibrator, scores):
    columns = calibrator.predict_proba(np.asarray(scores, dtype=np.float64).reshape(-1, 1))
    return columns[:, list(calibrator.classes_).index(1)]


def gamma_value(gamma, n_features, train_var):
    if gamma is None:
        return 0.0
    if gamma == "scale":
        var = float(train_var) if float(train_var) > 0 else 1.0
        return 1.0 / (n_features * var)
    return float(gamma)


def selection_key(val_auc, params, n_features, train_var):
    return (-float(val_auc), float(params["C"]), gamma_value(params.get("gamma"), n_features, train_var))


def metric_block(labels, proba):
    pred = (proba >= 0.5).astype(np.int64)
    out = {
        "accuracy": float(accuracy_score(labels, pred)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "threshold": 0.5,
    }
    if len(np.unique(labels)) > 1:
        out["auc"] = float(roc_auc_score(labels, proba))
    return out


def write_csv(path, labels, proba):
    if len(labels) != len(proba):
        raise RuntimeError("prediction length does not match the test file")
    if not np.isfinite(proba).all():
        raise RuntimeError(f"non-finite scores for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        handle.write("idx,y_true,y_score\n")
        for idx, (label, score) in enumerate(zip(labels, proba)):
            handle.write(f"{idx},{int(label)},{float(score):.8f}\n")


def grid_for(args, linear):
    if linear:
        values = (args.C,) if args.C is not None else C_GRID
        return [{"C": float(c)} for c in values]
    if args.C is not None:
        gamma = args.gamma if args.gamma == "scale" else float(args.gamma)
        return [{"C": float(args.C), "gamma": gamma}]
    points = []
    for c in C_GRID:
        for gamma in GAMMA_GRID:
            points.append({"C": float(c), "gamma": gamma if gamma == "scale" else float(gamma)})
    return points


def train_one(exp, args):
    spec = EXPERIMENTS[exp]
    linear = bool(args.linear)
    pack = load_arrays(SPLIT, ["X_train", "y_train", "X_val", "y_val", "subset20k_idx"])
    images, labels, train_on = training_set(pack, linear)
    val_images, val_labels = pack["X_val"], pack["y_val"]
    for name, batch, y in (("train", images, labels), ("val", val_images, val_labels)):
        check_images(batch, f"{exp} {name}")
        check_labels(y, f"{exp} {name}")

    kernel = "linear" if linear else "rbf"
    print(
        f"{exp}: {kernel} on {train_on}, feature={spec['fn'].__name__}, "
        f"aug={spec['aug']}, n_train={len(labels)}",
        flush=True,
    )
    train_key = f"{spec['fn'].__name__}__train__{train_on}" + ("__aug" if spec["aug"] else "")
    train_feats = cached_features(
        train_key, images, spec["fn"], spec["dim"], spec["aug"], f"{exp} train",
    )
    val_feats = cached_features(
        f"{spec['fn'].__name__}__val", val_images, spec["fn"], spec["dim"], False, f"{exp} val",
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_feats)
    x_val = scaler.transform(val_feats)
    train_var = float(x_train.var())
    n_features = int(x_train.shape[1])
    grid = grid_for(args, linear)
    print(f"tuning {len(grid)} setting(s) by validation ROC-AUC", flush=True)

    records = []
    best = None
    for params in grid:
        started = time.perf_counter()
        clf = make_estimator(params, linear)
        clf.fit(x_train, labels)
        val_auc = float(roc_auc_score(val_labels, fake_scores(clf, x_val)))
        row = dict(params)
        row["val_auc"] = val_auc
        row["seconds"] = round(time.perf_counter() - started, 1)
        records.append(row)
        key = selection_key(val_auc, params, n_features, train_var)
        if best is None or key < best[0]:
            best = (key, clf, row)
        gamma = params.get("gamma", "-")
        print(f"  C={params['C']} gamma={gamma} val_auc={val_auc:.4f} ({row['seconds']}s)", flush=True)

    _, clf, best_row = best
    for row in records:
        row["selected"] = row is best_row
    val_scores = fake_scores(clf, x_val)
    calibrator = fit_calibrator(val_scores, val_labels)
    train_proba = probabilities(calibrator, fake_scores(clf, x_train))
    val_proba = probabilities(calibrator, val_scores)
    n_support = int(clf.n_support_.sum()) if hasattr(clf, "n_support_") else None

    payload = {
        "exp": exp,
        "seed": SEED,
        "kernel": kernel,
        "params": {k: best_row[k] for k in ("C", "gamma") if k in best_row},
        "train_on": train_on,
        "aug": spec["aug"],
        "feature": spec["fn"].__name__,
        "preprocess": preprocess_stamp(),
        "scaler": scaler,
        "clf": clf,
        "calibrator": calibrator,
    }
    model_path = MODELS / f"{exp}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = model_path.with_suffix(".joblib.tmp")
    joblib.dump(payload, temporary)
    temporary.replace(model_path)

    train_metrics = metric_block(labels, train_proba)
    val_metrics = metric_block(val_labels, val_proba)
    train_metrics["images"] = "augmented training images" if spec["aug"] else "training images"
    val_metrics["images"] = "validation images, without augmentation"
    report = {
        "exp": exp,
        "seed": SEED,
        "kernel": kernel,
        "train_on": train_on,
        "n_train": class_counts(labels),
        "n_val": class_counts(val_labels),
        "feature": spec["fn"].__name__,
        "feature_dim": spec["dim"],
        "aug": spec["aug"],
        "aug_protocol": (
            "RandomJpegBlur on training images only; Python random seed 42; "
            "JPEG quality 50-95 with probability 0.5, then blur sigma 0-1.5 "
            "with probability 0.5; row order of the training array"
            if spec["aug"] else None
        ),
        "selection_metric": "validation ROC-AUC of decision_function",
        "tie_break": "smaller C, then smaller gamma",
        "tuned": args.C is None,
        "grid": records,
        "selected": payload["params"],
        "n_support": n_support,
        "calibration": "LogisticRegression sigmoid on validation decision scores; y_score is P(FAKE)",
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "val_auc_decision": best_row["val_auc"],
        "preprocess": payload["preprocess"],
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__},
        "model": str(model_path.relative_to(ROOT)),
    }
    dump_json(LOGS / f"{exp}_train.json", report)
    print(
        f"selected {payload['params']}  val_auc={best_row['val_auc']:.4f}  "
        f"val_acc={report['val_metrics']['accuracy']:.4f}  wrote {model_path}",
        flush=True,
    )


def load_model(exp):
    path = MODELS / f"{exp}.joblib"
    if not path.exists():
        raise SystemExit(f"missing {path}; train {exp} first")
    payload = joblib.load(path)
    spec = EXPERIMENTS[exp]
    if payload.get("exp") != exp or payload.get("feature") != spec["fn"].__name__ or payload.get("aug") != spec["aug"]:
        raise SystemExit(f"{path} does not match the {exp} feature setup")
    if payload.get("preprocess") != preprocess_stamp():
        print(
            f"warning: {exp} was trained against a different preprocess/__init__.py; retrain before using these scores",
            flush=True,
        )
    return payload


def eval_one(exp, testset, payload):
    spec = EXPERIMENTS[exp]
    path = test_path(testset)
    pack = load_arrays(path, ["X_test", "y_test"])
    images, labels = pack["X_test"], pack["y_test"]
    check_images(images, f"{testset}")
    check_labels(labels, f"{testset}")
    if len(images) != len(labels):
        raise SystemExit(f"{path} has {len(images)} images and {len(labels)} labels")
    features = cached_features(
        f"{spec['fn'].__name__}__test__{testset}",
        images,
        spec["fn"],
        spec["dim"],
        False,
        f"{exp} {testset}",
    )
    scores = fake_scores(payload["clf"], payload["scaler"].transform(features))
    proba = probabilities(payload["calibrator"], scores)
    csv_path = RESULTS / f"{exp}__{testset}.csv"
    write_csv(csv_path, labels, proba)
    metrics = metric_block(labels, proba)
    metrics["n"] = int(len(labels))
    names = ("accuracy", "precision", "recall", "f1", "auc")
    shown = " ".join(f"{name}={metrics[name]:.4f}" for name in names if name in metrics)
    print(f"wrote {csv_path.relative_to(ROOT)}  n={metrics['n']}  {shown}", flush=True)
    return metrics


def eval_exp(exp, testsets):
    payload = load_model(exp)
    results = {}
    for testset in testsets:
        results[testset] = eval_one(exp, testset, payload)
    log_path = LOGS / f"{exp}_eval.json"
    previous = {}
    if log_path.exists():
        try:
            previous = json.loads(log_path.read_text()).get("results", {})
        except json.JSONDecodeError:
            previous = {}
    previous.update(results)
    dump_json(log_path, {
        "exp": exp,
        "kernel": payload["kernel"],
        "params": payload["params"],
        "train_on": payload["train_on"],
        "feature": payload["feature"],
        "aug": payload["aug"],
        "y_score": "P(FAKE) after the validation sigmoid",
        "results": previous,
    })


def check_train_args(parser, args):
    if args.C is not None and args.C <= 0:
        parser.error("--C must be positive")
    if args.linear and args.gamma is not None:
        parser.error("the linear SVM has no gamma")
    if not args.linear and (args.C is None) != (args.gamma is None):
        parser.error("pass --C and --gamma together to skip the RBF grid")
    if args.gamma is not None and args.gamma != "scale":
        try:
            gamma = float(args.gamma)
        except ValueError:
            parser.error("--gamma must be 'scale' or a positive number")
        if gamma <= 0:
            parser.error("--gamma must be positive")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="cmd", required=True)

    def add_exp(command):
        command.add_argument("--exp", required=True, choices=[*EXPERIMENTS, "all"])

    train = commands.add_parser("train", help="tune on val and save models/<exp>.joblib")
    add_exp(train)
    train.add_argument("--linear", action="store_true", help="LinearSVC on all 90,000 training images")
    train.add_argument("--C", type=float, default=None, help="fit this C and skip the grid")
    train.add_argument("--gamma", default=None, help="RBF gamma: scale or a positive number")

    evaluate = commands.add_parser("eval", help="write results/svm/results/<exp>__<testset>.csv")
    add_exp(evaluate)
    evaluate.add_argument("--testset", default="all", choices=[*TESTSETS, "all"])

    run = commands.add_parser("run", help="train, then eval")
    add_exp(run)
    run.add_argument("--linear", action="store_true", help="LinearSVC on all 90,000 training images")
    run.add_argument("--C", type=float, default=None, help="fit this C and skip the grid")
    run.add_argument("--gamma", default=None, help="RBF gamma: scale or a positive number")
    run.add_argument("--testset", default="all", choices=[*TESTSETS, "all"])
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd in ("train", "run"):
        check_train_args(parser, args)
    experiments = list(EXPERIMENTS) if args.exp == "all" else [args.exp]
    testsets = list(TESTSETS) if getattr(args, "testset", "all") == "all" else [args.testset]
    if args.cmd in ("train", "run"):
        for exp in experiments:
            train_one(exp, args)
    if args.cmd in ("eval", "run"):
        for exp in experiments:
            eval_exp(exp, testsets)


if __name__ == "__main__":
    main()
