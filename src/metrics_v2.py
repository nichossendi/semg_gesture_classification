"""Metrics for the v2 protocol: end-to-end (with rest) and gesture identification (active windows only)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, recall_score


def end_to_end_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, float]:
    """
    Metrics over every window, rest included.

    Plain accuracy is reported only because it is familiar: once the vocabulary is
    small, rest is 85-92% of windows and accuracy mostly measures rest. Balanced
    accuracy (mean per-class recall) and macro-F1 weight every class equally.
    """
    labels = list(range(n_classes))
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(recall_score(y_true, y_pred, labels = labels, average = "macro", zero_division = 0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels = labels, average = "macro", zero_division = 0)),
    }


def gesture_metrics(y_true: np.ndarray, gesture_proba: np.ndarray) -> dict[str, float]:
    """
    Gesture identification given that the user is moving: only windows whose true
    label is a gesture are scored, and the prediction is the best gesture
    (column 0, rest, is ignored). This is how Ninapro-style results are usually
    quoted, and it answers "which gesture?" separately from "is the user moving?".
    """
    n_classes = gesture_proba.shape[1]
    active = y_true > 0
    if not np.any(active):
        raise ValueError("No active windows to score.")
    predicted = gesture_proba[active][:, 1:].argmax(axis = 1) + 1
    truth = y_true[active]
    labels = list(range(1, n_classes))
    return {
        "gesture_accuracy": float(np.mean(predicted == truth)),
        "gesture_macro_f1": float(f1_score(truth, predicted, labels = labels, average = "macro", zero_division = 0)),
    }
