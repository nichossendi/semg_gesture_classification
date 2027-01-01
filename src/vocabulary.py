"""Gesture-vocabulary selection by greedy backward elimination."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def per_class_f1(confusion: np.ndarray) -> np.ndarray:
    """F1 per class from a confusion matrix (rows = true, columns = predicted)."""
    true_positive = np.diag(confusion).astype(float)
    recall = true_positive / np.maximum(confusion.sum(axis = 1), 1)
    precision = true_positive / np.maximum(confusion.sum(axis = 0), 1)
    return 2 * precision * recall / np.maximum(precision + recall, 1e-12)


def greedy_backward_selection(
    classes: Sequence[int],
    confusion_for: Callable[[list[int]], np.ndarray],
    *,
    min_classes: int,
) -> list[dict]:
    """
    Repeatedly drop the class with the lowest F1 until `min_classes` remain.

    `confusion_for(classes)` must fit and score a model on exactly those classes
    and return its confusion matrix (rows/columns in the order of `classes`).
    Returns one record per set size, largest first, so the whole path can be
    reported and the chosen size justified. Ties drop the lowest class id, so
    the result is deterministic.

    Selecting a vocabulary this way is vocabulary design: it picks gestures a
    classifier can tell apart on the development subjects, so reported results
    describe that vocabulary, not the full gesture set.
    """
    current = sorted(classes)
    if min_classes < 2 or min_classes > len(current):
        raise ValueError(f"min_classes must be between 2 and {len(current)}, got {min_classes}.")

    path: list[dict] = []
    while True:
        confusion = confusion_for(list(current))
        f1 = per_class_f1(confusion)
        path.append(
            {
                "n_classes": len(current),
                "classes": list(current),
                "accuracy": float(np.trace(confusion) / max(confusion.sum(), 1)),
                "macro_f1": float(f1.mean()),
            }
        )
        if len(current) == min_classes:
            return path
        dropped = current[int(np.argmin(f1))]
        current = [c for c in current if c != dropped]
