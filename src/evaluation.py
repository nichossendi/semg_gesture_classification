"""
Shared, model-agnostic evaluation helpers for the holdout run and
the error analysis built on top of it.

These are kept as pure functions, free of any model-loading or file I/O,
specifically so they can be unit-tested against small synthetic arrays
without needing a trained model, a GPU, or the real dataset on disk.
scripts/evaluate_holdout.py and scripts/error_analysis.py are the thin
orchestration layers that load the real models/data and call into these.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

EXERCISE_GROUPS = ("rest", "exercise_B", "exercise_C")

def exercise_group_for_label(label_name: str) -> str:
    """
    Maps a composite label name (e.g. "rest", "2_5", "3_12") back to its
    exercise group, mirroring the composite-label scheme from
    src/windows.py (`_composite_label`): rest is unified across
    exercises, active labels are "{exercise}_{restimulus}".
    """
    if label_name == "rest":
        return "rest"
    if label_name.startswith("2_"):
        return "exercise_B"
    if label_name.startswith("3_"):
        return "exercise_C"
    raise ValueError(f"Unrecognized label name format: {label_name!r}")

def collapse_confusion_matrix(cm: np.ndarray, target_names: list[str]):
    """
    Collapses a fine-grained (e.g. 41x41) confusion matrix down to a
    3x3 matrix over {rest, exercise_B, exercise_C}. The fine-grained
    matrix is accurate but unreadable by eye at 41 classes. This
    coarser view is the one a human can actually sanity-check.
    """
    group_idx = {g: i for i, g in enumerate(EXERCISE_GROUPS)}
    group_of = [exercise_group_for_label(name) for name in target_names]

    collapsed = np.zeros((3, 3), dtype = int)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            collapsed[group_idx[group_of[i]], group_idx[group_of[j]]] += cm[i, j]
    return collapsed, list(EXERCISE_GROUPS)

def top_confusions_for_class(
    cm: np.ndarray,
    target_names: list[str],
    true_label: str,
    k: int = 3,
    exclude_self: bool = True,
):
    """
    For a given true class, returns the top-k classes its true windows
    actually got predicted as, sorted by count descending, as a list of
    (predicted_label, count, fraction_of_true_class) tuples. The fraction
    (count / this class's total true windows) is the number worth reading,
    not the raw count, since classes differ wildly in support size.
    Classes with zero misclassifications return an empty list.
    """
    idx = target_names.index(true_label)
    row = cm[idx].astype(float)
    row_total = row.sum()

    order = np.argsort(row)[::-1]
    results = []
    for j in order:
        if exclude_self and j == idx:
            continue
        if row[j] == 0:
            continue
        fraction = float(row[j] / row_total) if row_total > 0 else 0.0
        results.append((target_names[j], int(row[j]), fraction))
        if len(results) >= k:
            break
    return results

def exercise_confusion_breakdown(cm: np.ndarray, target_names: list[str]) -> dict:
    """
    Row-normalizes the collapsed 3x3 (rest/exercise_B/exercise_C)
    confusion matrix so each true group's row reads as "what fraction of
    this group's true windows got predicted as each group" (rows sum to
    ~1.0). This is the number that separates two different kinds of
    error that a raw count cannot: rest<->active confusion (arguably more
    forgivable for a prosthetic-control use case, a stalled response)
    vs. one active gesture mistaken for a different active gesture
    (arguably more dangerous, a wrong grasp, not just a missed one).
    """
    collapsed, groups = collapse_confusion_matrix(cm, target_names)
    collapsed = collapsed.astype(float)
    row_totals = collapsed.sum(axis = 1, keepdims = True)
    row_totals_safe = np.where(row_totals == 0, 1, row_totals)
    normalized = collapsed / row_totals_safe

    return {
        groups[i]: {f"predicted_as_{groups[j]}": float(normalized[i, j]) for j in range(len(groups))}
        for i in range(len(groups))
    }

def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject: np.ndarray,
    label_names: dict[int, str],
    model_name: str,
):
    """
    Full scoring bundle for one model's predictions on one split:
    overall accuracy/macro-F1, a full per-class classification report,
    a confusion matrix, and a per-subject accuracy/macro-F1 breakdown
    (this is what lets us check whether the subject-23-weakest /
    subject-16-strongest pattern replicates on holdout).

    Returns (results_dict, confusion_matrix, target_names) so the caller
    can both save results_dict as JSON and plot the confusion matrix
    against target_names.
    """
    label_ids_sorted = sorted(label_names.keys())
    target_names = [label_names[i] for i in label_ids_sorted]

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average = "macro", labels = label_ids_sorted, zero_division = 0)
    report = classification_report(
        y_true,
        y_pred,
        labels = label_ids_sorted,
        target_names = target_names,
        output_dict = True,
        zero_division = 0,
    )
    cm = confusion_matrix(y_true, y_pred, labels = label_ids_sorted)

    per_subject = {}
    for s in sorted(set(subject.tolist())):
        mask = subject == s
        per_subject[str(s)] = {
            "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 4),
            "macro_f1": round(
                float(
                    f1_score(
                        y_true[mask],
                        y_pred[mask],
                        average = "macro",
                        labels = label_ids_sorted,
                        zero_division = 0,
                    )
                ),
                4,
            ),
            "n_windows": int(mask.sum()),
        }

    results = {
        "model": model_name,
        "split": "holdout",
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(macro_f1), 4),
        "n_samples": int(len(y_true)),
        "classification_report": report,
        "per_subject": per_subject,
    }
    return results, cm, target_names

def get_first_present(d: Optional[dict], *keys, default = "N/A"):
    """
    Defensive lookup across a few candidate key-name guesses in an
    already saved results JSON from an earlier day. We do not control
    the exact key names those files used, so rather than crash or
    silently misreport, this returns `default` when nothing matches,
    making a stale guess visible instead of invisible.
    """
    if d is None:
        return default
    for k in keys:
        if k in d:
            return d[k]
    return default

def extract_lda_validation_macro_f1(lda_val: Optional[dict], default = "N/A"):
    """
    reports/lda_baseline_results.json (confirmed against the real file)
    nests both priors variants under "empirical_priors" / "uniform_priors"
    and names the one actually saved as the model via a top-level
    "saved_model_priors" key. There is no flat top-level "macro_f1" to
    find, which is why a get_first_present guess over flat keys could not
    resolve it. This follows that same saved_model_priors indirection
    rather than guessing a variant, so it always reports the number for
    whichever variant was actually saved to lda_baseline.joblib.
    """
    if lda_val is None:
        return default
    priors = lda_val.get("saved_model_priors")
    if priors is not None:
        variant = lda_val.get(f"{priors}_priors")
        if isinstance(variant, dict) and "validation_macro_f1" in variant:
            return variant["validation_macro_f1"]
    # Fall back to flat-key guesses in case a different results format
    # is ever saved here instead.
    return get_first_present(lda_val, "macro_f1", "val_macro_f1", "validation_macro_f1", default = default)

def build_final_results_table(
    lda_val: Optional[dict],
    cnn_val: Optional[dict],
    lda_holdout: dict,
    cnn_holdout: dict,
) -> str:
    """
    Builds the markdown table that puts holdout macro-F1/accuracy next
    to each model's already reported validation macro-F1, so the final
    number is not reported in isolation from everything that came before.
    """
    lda_val_f1 = extract_lda_validation_macro_f1(lda_val)
    cnn_val_f1 = get_first_present(cnn_val, "best_val_macro_f1", "val_macro_f1", "macro_f1")

    lines = [
        "| Model | Validation macro-F1 | Holdout macro-F1 | Holdout accuracy |",
        "|---|---|---|---|",
        f"| LDA (empirical priors) | {lda_val_f1} | {lda_holdout['macro_f1']} | {lda_holdout['accuracy']} |",
        f"| CNN (lr = 3e-4) | {cnn_val_f1} | {cnn_holdout['macro_f1']} | {cnn_holdout['accuracy']} |",
    ]
    return "\n".join(lines)

_REPORT_AGGREGATE_KEYS = {"accuracy", "macro avg", "weighted avg"}

def find_collapsed_classes(report: dict, threshold: float = 0.0) -> list[str]:
    """
    Returns the class names in a sklearn classification_report
    (output_dict = True) whose recall is at or below `threshold`. The
    default (0.0) finds classes a model never predicts at all, a
    stronger, more specific failure than merely low recall, and the one
    that showed up for LDA (2_3, 2_5, 2_6, 3_9: precision AND
    recall both exactly 0). Skips the aggregate keys sklearn adds
    ("accuracy", "macro avg", "weighted avg").
    """
    collapsed = []
    for class_name, metrics in report.items():
        if class_name in _REPORT_AGGREGATE_KEYS or not isinstance(metrics, dict):
            continue
        if metrics.get("recall", 1.0) <= threshold:
            collapsed.append(class_name)
    return sorted(collapsed)

def class_f1_gap_table(lda_report: dict, cnn_report: dict) -> list[dict]:
    """
    Per-class F1 for both models side by side, plus gap = cnn_f1 - lda_f1,
    sorted by gap descending (biggest CNN advantage first, biggest LDA
    advantage last). This is what actually answers "does CNN beat LDA
    everywhere, or just on the one or two classes that stood out by eye?"
    rather than relying on a single example (2_13) to represent all 41
    classes. Only includes classes present in both reports, which should
    be all of them, but guards against a label_encoding mismatch between
    the two saved results files.
    """
    class_names = sorted((set(lda_report) & set(cnn_report)) - _REPORT_AGGREGATE_KEYS)
    rows = []
    for name in class_names:
        lda_f1 = lda_report[name]["f1-score"]
        cnn_f1 = cnn_report[name]["f1-score"]
        rows.append(
            {
                "class": name,
                "lda_f1": round(lda_f1, 4),
                "cnn_f1": round(cnn_f1, 4),
                "gap_cnn_minus_lda": round(cnn_f1 - lda_f1, 4),
            }
        )
    rows.sort(key = lambda r: r["gap_cnn_minus_lda"], reverse = True)
    return rows

def top_confused_predictions(
    cm: np.ndarray,
    target_names: list[str],
    true_class_name: str,
    top_n: int = 5,
    exclude_self: bool = True,
) -> list[dict]:
    """
    For one true class, returns the top_n predicted classes by count from
    its confusion-matrix row, each with its raw count and its share of
    that true class's total holdout support. exclude_self = True (default)
    leaves out the diagonal (correct predictions), since this is meant to
    answer "what does the model predict INSTEAD of the right answer",
    the classification report already reports recall for "how often is
    it right".
    """
    if true_class_name not in target_names:
        raise ValueError(f"{true_class_name!r} not found in target_names")
    row_idx = target_names.index(true_class_name)
    row = cm[row_idx].astype(float)
    total = row.sum()

    candidates = []
    for col_idx, count in enumerate(row):
        if exclude_self and col_idx == row_idx:
            continue
        if count <= 0:
            continue
        candidates.append((target_names[col_idx], int(count)))

    candidates.sort(key = lambda item: item[1], reverse = True)
    top = candidates[:top_n]
    return [
        {
            "predicted_class": name,
            "count": count,
            "fraction_of_true_class": round(count / total, 4) if total > 0 else 0.0,
        }
        for name, count in top
    ]