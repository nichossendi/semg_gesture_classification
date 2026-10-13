"""
Shared, model-agnostic evaluation helpers for the holdout run.

These are kept as pure functions, free of any model-loading or file I/O,
specifically so they can be unit-tested against small synthetic arrays
without needing a trained model, a GPU, or the real dataset on disk.
scripts/evaluate_holdout.py is the thin orchestration layer that loads
the real models/data and calls into these.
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
    matrix is accurate but unreadable by eye at 41 classes; this
    coarser view is the one a human can actually sanity check.
    """
    group_idx = {g: i for i, g in enumerate(EXERCISE_GROUPS)}
    group_of = [exercise_group_for_label(name) for name in target_names]

    collapsed = np.zeros((3, 3), dtype = int)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            collapsed[group_idx[group_of[i]], group_idx[group_of[j]]] += cm[i, j]
    return collapsed, list(EXERCISE_GROUPS)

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
    already-saved results JSON from an earlier day. We do not control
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
    "saved_model_priors" key There is no flat top-level "macro_f1" to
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
    to each model's already-reported validation macro-F1, so the final
    number is not reported in isolation from everything that came before.
    """
    lda_val_f1 = extract_lda_validation_macro_f1(lda_val)
    cnn_val_f1 = get_first_present(cnn_val, "best_val_macro_f1", "val_macro_f1", "macro_f1")

    lines = [
        "| Model | Validation macro-F1 | Holdout macro-F1 | Holdout accuracy |",
        "|---|---|---|---|",
        f"| LDA (empirical priors) | {lda_val_f1} | {lda_holdout['macro_f1']} | {lda_holdout['accuracy']} |",
        f"| CNN (lr=3e-4) | {cnn_val_f1} | {cnn_holdout['macro_f1']} | {cnn_holdout['accuracy']} |",
    ]
    return "\n".join(lines)