"""Team results tool (plan v4, task 5.T): read every results CSV -> Tables 1-3, metrics, confusion
matrices, ROC, robustness and generalization plots for slide 8.

  python resnet/make_tables.py                                  # results/ -> resnet/report/
  python resnet/make_tables.py --results results --out resnet/report --bootstrap 1000

Inputs
  results/<exp>__<testset>.csv          main runs (seed 42), columns idx,y_true,y_score
  results/seeds/<exp>_s<seed>__<ts>.csv extra seeds (optional) -> seeds_summary.*
  results/extra/<name>__<ts>.csv        extra/control runs (optional) -> extra rows in all_metrics.csv
Every CSV is validated against the label array of its test file (idx permutation, y_true match,
score range). Positive class = FAKE (1); threshold 0.5.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_DATA, DEFAULT_RESULTS, RESNET_DIR, TESTSETS, load_labels  # noqa: E402

REGISTRY = {  # exp -> (model, condition)
    "svm_fft": ("svm", "fft"), "svm_res": ("svm", "res"),
    "svm_fft_aug": ("svm", "aug(fft)"), "svm_res_aug": ("svm", "aug(res)"),
    **{f"resnet50_{c}": ("resnet50", c) for c in ("raw", "aug", "res", "fft")},
    **{f"vit_b16_{c}": ("vit_b16", c) for c in ("raw", "aug", "res", "fft")},
    **{f"clip_{c}": ("clip", c) for c in ("raw", "res", "fft")},
}
MODEL_ORDER = ["svm", "resnet50", "vit_b16", "clip"]
MODEL_LABEL = {"svm": "SVM (baseline)", "resnet50": "ResNet-50", "vit_b16": "ViT-B/16", "clip": "CLIP zero-shot"}
COND_COLS = ["raw", "aug", "res", "fft"]
NOT_APPLICABLE = {("svm", "raw"), ("clip", "aug")}
TESTSET_ORDER = list(TESTSETS)
ROBUST_TS = ["clean", "jpeg_q90", "jpeg_q70", "jpeg_q50", "blur_s0.5", "blur_s1.0", "blur_s1.5"]
SHORTCUT_NOTE = ("Reference: logistic regression on 9 global image statistics (no pixels) reaches "
                 "70.6% acc / 0.776 AUC on clean test (baseline/DATA_CARD.md).")


# --------------------------------------------------------------------------- loading / validation
def validate(df: pd.DataFrame, y_ref: np.ndarray) -> list:
    problems = []
    if list(df.columns) != ["idx", "y_true", "y_score"]:
        return [f"columns {list(df.columns)} != ['idx', 'y_true', 'y_score']"]
    if df.isna().any().any():
        problems.append("contains NaN")
    if len(df) != len(y_ref):
        problems.append(f"{len(df)} rows but test file has {len(y_ref)}")
    idx = df["idx"].to_numpy()
    if not np.issubdtype(idx.dtype, np.integer) or not np.array_equal(np.sort(idx), np.arange(len(y_ref))):
        problems.append("idx is not a permutation of 0..N-1")
    elif not np.array_equal(df["y_true"].to_numpy(), y_ref[idx]):
        problems.append(f"y_true does not match the test file at {(df['y_true'].to_numpy() != y_ref[idx]).sum()} rows")
    s = df["y_score"].to_numpy()
    if not np.issubdtype(s.dtype, np.number) or s.min() < 0 or s.max() > 1:
        problems.append("y_score outside [0,1] (must be P(FAKE))")
    return problems


def compute_metrics(y, s, thr=0.5) -> dict:
    from sklearn.metrics import roc_auc_score
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(y), "accuracy": (tp + tn) / len(y), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "auc": roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan,
            "real_recall": tn / (tn + fp) if tn + fp else 0.0, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def bootstrap_acc(y, s, n_boot, seed=42):
    rng = np.random.default_rng(seed)
    correct = ((s >= 0.5).astype(int) == y).astype(np.float32)
    accs = np.array([correct[rng.integers(0, len(y), len(y))].mean() for _ in range(n_boot)])
    return np.percentile(accs, [2.5, 97.5])


def scan(results_dir: Path, data_dir: Path, n_boot: int):
    labels, rows, problems, scores = {}, [], [], {}

    def handle(path, source, exp, ts, seed=None):
        if ts not in TESTSETS:
            problems.append(f"{path.name}: unknown testset '{ts}'"); return
        if ts not in labels:
            labels[ts] = load_labels(ts, data_dir)
        df = pd.read_csv(path)
        bad = validate(df, labels[ts])
        if bad:
            problems.extend(f"{path.relative_to(results_dir)}: {b}" for b in bad); return
        df = df.sort_values("idx")
        y, s = df["y_true"].to_numpy(), df["y_score"].to_numpy(dtype=float)
        model, cond = REGISTRY.get(exp, ("extra", exp))
        row = {"source": source, "exp": exp, "model": model, "condition": cond, "seed": seed, "testset": ts,
               **compute_metrics(y, s)}
        if n_boot and ts == "clean" and source == "main":
            row["acc_ci_lo"], row["acc_ci_hi"] = bootstrap_acc(y, s, n_boot)
        rows.append(row)
        if source == "main":
            scores[(exp, ts)] = (y, s)

    for path in sorted(results_dir.glob("*.csv")):
        if "__" not in path.stem:
            continue
        exp, ts = path.stem.split("__", 1)
        if exp not in REGISTRY:
            problems.append(f"{path.name}: unknown experiment '{exp}' (not in plan v4 names), ignored"); continue
        handle(path, "main", exp, ts, 42)
    for path in sorted((results_dir / "seeds").glob("*.csv")):
        m = re.fullmatch(r"(.+)_s(\d+)__(.+)", path.stem)
        if not m or m.group(1) not in REGISTRY:
            problems.append(f"seeds/{path.name}: expected <exp>_s<seed>__<testset>.csv"); continue
        handle(path, "seed", m.group(1), m.group(3), int(m.group(2)))
    for path in sorted((results_dir / "extra").glob("*.csv")):
        if "__" in path.stem:
            exp, ts = path.stem.split("__", 1)
            handle(path, "extra", exp, ts)
    return pd.DataFrame(rows), problems, scores


# --------------------------------------------------------------------------- tables
def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def pct(x):
    return "pending" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.2f}"


def fmt_auc(x):
    return "pending" if x is None else f"{x:.4f}"


def lookup(main, exp, ts, col):
    r = main[(main.exp == exp) & (main.testset == ts)]
    return None if r.empty else float(r.iloc[0][col])


def table1(main):
    rows, long = [], []
    for model in MODEL_ORDER:
        row = {"Model": MODEL_LABEL[model]}
        for cond in COND_COLS:
            if (model, cond) in NOT_APPLICABLE:
                row[cond] = "—"; continue
            exps = ([("fft+aug", "svm_fft_aug"), ("res+aug", "svm_res_aug")] if (model, cond) == ("svm", "aug")
                    else [("", next(e for e, mc in REGISTRY.items() if mc == (model, cond)))])
            parts = []
            for tag, exp in exps:
                acc, auc = lookup(main, exp, "clean", "accuracy"), lookup(main, exp, "clean", "auc")
                long.append({"model": model, "condition": cond, "exp": exp, "accuracy": acc, "auc": auc})
                cell = "pending" if acc is None else f"{100 * acc:.2f} / {auc:.4f}"
                parts.append(f"{tag}: {cell}" if tag else cell)
            row[cond] = "<br>".join(parts)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(long)


def exps_present(main):
    present = set(main.exp)
    return [e for e in REGISTRY if e in present]


def table2(main):
    rows = []
    for exp in exps_present(main):
        rows.append({"exp": exp, **{ts: pct(lookup(main, exp, ts, "accuracy")) for ts in ROBUST_TS},
                     "FAKE recall blur_s1.5": pct(lookup(main, exp, "blur_s1.5", "recall")),
                     "REAL recall blur_s1.5": pct(lookup(main, exp, "blur_s1.5", "real_recall"))})
    return pd.DataFrame(rows)


def table3(main):
    rows = []
    for exp in exps_present(main):
        c, a, b = (lookup(main, exp, ts, "accuracy") for ts in ("clean", "othergen_a", "othergen_b"))
        d = lambda u, v: "pending" if u is None or v is None else f"{100 * (u - v):+.2f}"  # noqa: E731
        rows.append({"exp": exp, "clean acc": pct(c), "othergen_a acc": pct(a), "othergen_b acc": pct(b),
                     "Δ generator (a−clean)": d(a, c), "Δ real source (b−a)": d(b, a),
                     "othergen_a AUC": fmt_auc(lookup(main, exp, "othergen_a", "auc")),
                     "othergen_b AUC": fmt_auc(lookup(main, exp, "othergen_b", "auc"))})
    return pd.DataFrame(rows)


def best_per_model(main):
    clean = main[main.testset == "clean"]
    best = {}
    for model, g in clean.groupby("model"):
        best[model] = g.loc[g["auc"].idxmax(), "exp"]
    return best


# --------------------------------------------------------------------------- figures
def fig_confusion(ax, m, title):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(axis=1).max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({100 * cm[i, j] / cm[i].sum():.1f}%)", ha="center", va="center",
                    color="white" if cm[i, j] > cm.sum() / 4 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["REAL", "FAKE"]); ax.set_yticks([0, 1], ["REAL", "FAKE"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{title}\nacc {100 * m['accuracy']:.2f}%  F1 {m['f1']:.3f}  AUC {m['auc']:.4f}", fontsize=10)


def make_figures(main, scores, best, out, dl_models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    colors = {"svm": "#7f7f7f", "resnet50": "#1f77b4", "vit_b16": "#d62728", "clip": "#2ca02c"}
    styles = {"raw": "-", "aug": "--", "res": ":", "fft": "-.", "aug(fft)": "--", "aug(res)": (0, (1, 3))}
    figs = []
    clean = main[main.testset == "clean"].set_index("exp")

    # confusion matrices: best baseline vs best DL (selection rule: highest clean AUC)
    pairs = [("Best baseline", best.get("svm"))]
    dl_best = [best[m] for m in dl_models if m in best]
    if dl_best:
        pairs.append(("Best DL", max(dl_best, key=lambda e: clean.loc[e, "auc"])))
    pairs = [(t, e) for t, e in pairs if e]
    if pairs:
        fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4.2), squeeze=False)
        for ax, (t, e) in zip(axes[0], pairs):
            fig_confusion(ax, clean.loc[e], f"{t}: {e}")
            f2, a2 = plt.subplots(figsize=(4.6, 4.2))
            fig_confusion(a2, clean.loc[e], f"{t}: {e}")
            f2.tight_layout(); f2.savefig(out / f"cm_{e}.png", dpi=200); plt.close(f2)
            figs.append(f"cm_{e}.png")
        fig.suptitle("Clean test (n=20,000), threshold 0.5", fontsize=10)
        fig.tight_layout(); fig.savefig(out / "cm_compare.png", dpi=200); plt.close(fig)
        figs.append("cm_compare.png")

    # ROC on clean, best condition per model
    fig, ax = plt.subplots(figsize=(5, 5))
    for model in MODEL_ORDER:
        if model in best and (best[model], "clean") in scores:
            y, s = scores[(best[model], "clean")]
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, color=colors[model], label=f"{best[model]} (AUC {clean.loc[best[model], 'auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("False positive rate (REAL called FAKE)"); ax.set_ylabel("True positive rate (FAKE caught)")
    ax.set_title("ROC, clean test, best condition per model"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "roc_clean.png", dpi=200); plt.close(fig); figs.append("roc_clean.png")

    # robustness
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (name, tss, xt) in zip(axes, [("JPEG", ["clean", "jpeg_q90", "jpeg_q70", "jpeg_q50"],
                                           ["clean", "q90", "q70", "q50"]),
                                          ("Gaussian blur", ["clean", "blur_s0.5", "blur_s1.0", "blur_s1.5"],
                                           ["clean", "σ0.5", "σ1.0", "σ1.5"])]):
        for exp in exps_present(main):
            model, cond = REGISTRY[exp]
            ys = [lookup(main, exp, ts, "accuracy") for ts in tss]
            ys = [np.nan if v is None else 100 * v for v in ys]
            ax.plot(xt, ys, marker="o", ms=3, color=colors[model], linestyle=styles.get(cond, "-"), label=exp)
        ax.axhline(50, color="k", lw=0.6, ls=":"); ax.set_title(name); ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(out / "robustness.png", dpi=200); plt.close(fig); figs.append("robustness.png")

    # generalization
    exps = exps_present(main)
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(exps) + 2), 4.5))
    w = 0.27
    for k, (ts, c) in enumerate([("clean", "#4c72b0"), ("othergen_a", "#dd8452"), ("othergen_b", "#55a868")]):
        vals = [lookup(main, e, ts, "accuracy") for e in exps]
        ax.bar(np.arange(len(exps)) + (k - 1) * w, [np.nan if v is None else 100 * v for v in vals], w,
               label=ts, color=c)
    ax.axhline(50, color="k", lw=0.6, ls=":")
    ax.set_xticks(np.arange(len(exps)), exps, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)"); ax.set_title("Generalization: clean vs other generator (a) vs other real source (b)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "generalization.png", dpi=200); plt.close(fig)
    figs.append("generalization.png")
    return figs, pairs


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, default=RESNET_DIR / "report")
    p.add_argument("--bootstrap", type=int, default=0, help="bootstrap resamples for clean-accuracy 95%% CI")
    p.add_argument("--dl-models", nargs="+", default=["resnet50", "vit_b16"],
                   help="models eligible as 'best DL' for the confusion-matrix pair")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    allm, problems, scores = scan(args.results, args.data_dir, args.bootstrap)
    if allm.empty:
        print("No valid CSVs found."); print("\n".join(problems)); sys.exit(1)
    allm.to_csv(args.out / "all_metrics.csv", index=False, float_format="%.6f")
    main_df = allm[allm.source == "main"]

    t1, t1_long = table1(main_df)
    t2, t3 = table2(main_df), table3(main_df)
    t1_long.to_csv(args.out / "table1_clean.csv", index=False)
    t2.to_csv(args.out / "table2_robustness.csv", index=False)
    t3.to_csv(args.out / "table3_generalization.csv", index=False)
    best = best_per_model(main_df)
    (args.out / "best_conditions.json").write_text(json.dumps(
        {"rule": "highest AUC on clean test per model", "best": best}, indent=2))
    figs, pairs = make_figures(main_df, scores, best, args.out, args.dl_models)

    expected = [(e, ts) for e in REGISTRY for ts in TESTSET_ORDER]
    have = set(zip(main_df.exp, main_df.testset))
    pending = sorted({e for e, ts in expected if (e, ts) not in have})

    md = ["# Results summary (generated by resnet/make_tables.py)", "",
          f"Valid main CSVs: {len(main_df)} / {len(expected)} expected. Positive class = FAKE, threshold 0.5.", ""]
    if pending:
        md += [f"**Experiments with missing CSVs:** {', '.join(pending)}", ""]
    if problems:
        md += ["**Validation problems:**", ""] + [f"- {x}" for x in problems] + [""]
    md += ["## Table 1: model × preprocessing condition, clean test (Accuracy % / AUC)", "", md_table(t1), "",
           "— = not applicable by design (SVM uses hand-crafted features only, CLIP is not trained).",
           SHORTCUT_NOTE, "",
           "## Table 2: robustness (accuracy %)", "", md_table(t2), "",
           "## Table 3: generalization", "", md_table(t3), "",
           "othergen_a = Midjourney FAKE + CIFAKE REAL (changes the generator only); othergen_b = the same "
           "Midjourney FAKE + GenImage REAL (also changes the real-image source).", "",
           "## Best condition per model (rule: highest clean AUC)", "",
           md_table(pd.DataFrame([{"model": MODEL_LABEL[m], "exp": best[m]} for m in MODEL_ORDER if m in best])), "",
           f"Confusion matrices: {', '.join(e for _, e in pairs)}", ""]
    if args.bootstrap:
        ci = main_df[main_df.testset == "clean"][["exp", "accuracy", "acc_ci_lo", "acc_ci_hi"]].copy()
        ci = ci.sort_values("exp", key=lambda c: c.map(list(REGISTRY).index))
        ci["95% CI"] = [f"[{100 * lo:.2f}, {100 * hi:.2f}]" for lo, hi in zip(ci.acc_ci_lo, ci.acc_ci_hi)]
        ci["accuracy"] = ci["accuracy"].map(pct)
        md += [f"## Clean accuracy, bootstrap 95% CI ({args.bootstrap} resamples)", "",
               md_table(ci[["exp", "accuracy", "95% CI"]]), ""]
    seeds = allm[allm.source.isin(["main", "seed"])]
    multi = seeds.groupby(["exp", "testset"]).filter(lambda g: len(g) > 1)
    if not multi.empty:
        ss = multi.groupby(["exp", "testset"]).agg(n_seeds=("seed", "nunique"), acc_mean=("accuracy", "mean"),
                                                   acc_std=("accuracy", "std"), auc_mean=("auc", "mean"),
                                                   auc_std=("auc", "std")).reset_index()
        ss.to_csv(args.out / "seeds_summary.csv", index=False, float_format="%.6f")
        view = ss[ss.testset == "clean"].assign(
            acc=lambda d: [f"{100 * m:.2f} ± {100 * s:.2f}" for m, s in zip(d.acc_mean, d.acc_std)],
            auc=lambda d: [f"{m:.4f} ± {s:.4f}" for m, s in zip(d.auc_mean, d.auc_std)])
        md += ["## Seed variation, clean test (mean ± std)", "", md_table(view[["exp", "n_seeds", "acc", "auc"]]), ""]
    extra = allm[allm.source == "extra"]
    if not extra.empty:
        view = extra.assign(acc=extra.accuracy.map(pct), AUC=extra.auc.map(lambda v: f"{v:.4f}"))
        md += ["## Extra / control runs (accuracy %)", "", md_table(view[["exp", "testset", "acc", "AUC"]]), ""]
    md += ["## Figures", ""] + [f"- `{f}`" for f in figs]
    (args.out / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"{len(main_df)} valid main CSVs, {len(problems)} problems, {len(pending)} experiments incomplete")
    for x in problems:
        print("  PROBLEM:", x)
    print(f"wrote {args.out / 'summary.md'} + tables + {len(figs)} figures")


if __name__ == "__main__":
    main()
