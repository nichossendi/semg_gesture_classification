"""
Error analysis.

Builds on the holdout evaluation. Runs no model, this is pure
analysis over already computed holdout predictions, answering three
questions raised when the holdout numbers first came in:

1. How many classes does each model abandon outright (recall == 0), and
   is that abandonment shared between models (a genuinely hard class) or
   specific to one (a model-family weakness)?
2. Looking at every class, not just the one that stood out by eye
   (class 2_13). Which classes does each model actually win on, and by
   how much? Is CNN's advantage as one-sided as the headline macro-F1
   numbers suggest?
3. For the classes that stand out either way, what does each model
   predict INSTEAD of the right answer, and do errors mostly stay within
   an exercise group or cross rest/active and B/C boundaries?

Requires reports/holdout_{lda,cnn}_confusion_matrix.npy and
reports/holdout_target_names.json, which the evaluate_holdout.py
now saves alongside its PNGs. Rerun that script first if those files
do not exist yet (they will not if you ran evaluate_holdout.py before this
update).

Usage (from the repo root):
    python scripts/error_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Same reasoning as evaluate_holdout.py: running this script directly
# only puts scripts/ on sys.path, not the repo root, so src/ (a sibling
# directory) needs this before the `from src.*` imports below.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.evaluation import (
    class_f1_gap_table,
    collapse_confusion_matrix,
    find_collapsed_classes,
    top_confused_predictions,
)

REPORTS_DIR = REPO_ROOT / "reports"

TOP_N_GAP_CLASSES = 8
TOP_N_CONFUSIONS = 5
# Classes flagged by eye during review. Always included in the
# confusion-direction breakdown below regardless of whether they also
# turn up in the automatic top-gap list.
CLASSES_OF_INTEREST = ["2_3", "2_5", "2_6", "3_9", "2_13"]

def load_results(model_key: str) -> dict:
    path = REPORTS_DIR / f"holdout_{model_key}_results.json"
    with open(path) as f:
        return json.load(f)

def load_confusion_matrix(model_key: str) -> np.ndarray:
    path = REPORTS_DIR / f"holdout_{model_key}_confusion_matrix.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. This script needs the confusion matrix "
            "data that the updated evaluate_holdout.py now saves alongside "
            "its PNGs. Rerun `python scripts/evaluate_holdout.py` with "
            "the latest version first, then run this script."
        )
    return np.load(path)

def load_target_names() -> list[str]:
    with open(REPORTS_DIR / "holdout_target_names.json") as f:
        return json.load(f)

def print_collapsed_classes(lda_report: dict, cnn_report: dict):
    lda_collapsed = set(find_collapsed_classes(lda_report))
    cnn_collapsed = set(find_collapsed_classes(cnn_report))

    print(
        f"LDA: {len(lda_collapsed)} classes with recall == 0 (never predicted): "
        f"{sorted(lda_collapsed)}"
    )
    print(
        f"CNN: {len(cnn_collapsed)} classes with recall == 0 (never predicted): "
        f"{sorted(cnn_collapsed)}"
    )

    shared = lda_collapsed & cnn_collapsed
    lda_only = lda_collapsed - cnn_collapsed
    cnn_only = cnn_collapsed - lda_collapsed
    print(f"\nShared blind spots (both models give up): {sorted(shared) or 'none'}")
    print(f"LDA-only blind spots (CNN still predicts these sometimes): {sorted(lda_only) or 'none'}")
    print(f"CNN-only blind spots: {sorted(cnn_only) or 'none'}")
    return lda_collapsed, cnn_collapsed

def print_gap_table(lda_report: dict, cnn_report: dict) -> list[dict]:
    table = class_f1_gap_table(lda_report, cnn_report)

    print(f"\nTop {TOP_N_GAP_CLASSES} classes where CNN beats LDA by the widest F1 margin:")
    print(f"{'class':>8} {'lda_f1':>10} {'cnn_f1':>10} {'gap':>10}")
    for row in table[:TOP_N_GAP_CLASSES]:
        print(
            f"{row['class']:>8} {row['lda_f1']:>10.4f} {row['cnn_f1']:>10.4f} "
            f"{row['gap_cnn_minus_lda']:>10.4f}"
        )

    print(f"\nTop {TOP_N_GAP_CLASSES} classes where LDA beats CNN by the widest F1 margin:")
    print(f"{'class':>8} {'lda_f1':>10} {'cnn_f1':>10} {'gap':>10}")
    for row in table[-TOP_N_GAP_CLASSES:][::-1]:
        print(
            f"{row['class']:>8} {row['lda_f1']:>10.4f} {row['cnn_f1']:>10.4f} "
            f"{row['gap_cnn_minus_lda']:>10.4f}"
        )

    return table

def print_confusion_breakdown(lda_cm, cnn_cm, target_names, classes_of_interest):
    print(
        "\nConfusion breakdown for flagged classes (what each model predicts "
        "INSTEAD of the true label):"
    )
    for class_name in classes_of_interest:
        print(f"\n  true = {class_name}")
        for model_name, cm in (("LDA", lda_cm), ("CNN", cnn_cm)):
            top = top_confused_predictions(cm, target_names, class_name, top_n = TOP_N_CONFUSIONS)
            if not top:
                print(f"    {model_name}: no off-diagonal predictions recorded")
                continue
            parts = ", ".join(
                f"{t['predicted_class']} = {t['fraction_of_true_class']:.1%}" for t in top
            )
            print(f"    {model_name}: {parts}")

def exercise_error_summary(cm, target_names, model_name):
    collapsed, groups = collapse_confusion_matrix(cm, target_names)
    total = collapsed.sum()
    diag = np.trace(collapsed)
    off_diag = total - diag

    print(f"\n{model_name} exercise-level error breakdown ({'/'.join(groups)}):")
    for i, true_group in enumerate(groups):
        row_total = collapsed[i].sum()
        if row_total == 0:
            continue
        parts = ", ".join(f"{groups[j]} = {collapsed[i, j] / row_total:.1%}" for j in range(3))
        print(f"  true = {true_group}: {parts}")
    print(
        f"  Overall: {diag / total:.1%} correct at exercise-group level, "
        f"{off_diag / total:.1%} crossed a group boundary."
    )

def main():
    lda_results = load_results("lda")
    cnn_results = load_results("cnn")
    lda_report = lda_results["classification_report"]
    cnn_report = cnn_results["classification_report"]

    lda_cm = load_confusion_matrix("lda")
    cnn_cm = load_confusion_matrix("cnn")
    target_names = load_target_names()

    print("=" * 70)
    print("1. Collapsed classes (recall == 0)")
    print("=" * 70)
    lda_collapsed, cnn_collapsed = print_collapsed_classes(lda_report, cnn_report)

    print("\n" + "=" * 70)
    print("2. Per-class F1 gap (CNN - LDA)")
    print("=" * 70)
    gap_table = print_gap_table(lda_report, cnn_report)

    print("\n" + "=" * 70)
    print("3. Confusion direction for flagged classes")
    print("=" * 70)
    classes_of_interest = sorted(set(CLASSES_OF_INTEREST) | lda_collapsed)
    print_confusion_breakdown(lda_cm, cnn_cm, target_names, classes_of_interest)

    print("\n" + "=" * 70)
    print("4. Exercise-level error direction")
    print("=" * 70)
    exercise_error_summary(lda_cm, target_names, "LDA")
    exercise_error_summary(cnn_cm, target_names, "CNN")

    REPORTS_DIR.mkdir(parents = True, exist_ok = True)
    with open(REPORTS_DIR / "error_analysis_class_gap_table.json", "w") as f:
        json.dump(gap_table, f, indent = 2)
    print("\nWrote reports/error_analysis_class_gap_table.json")

if __name__ == "__main__":
    main()