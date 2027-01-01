"""Scoring helpers shared by the v2 rungs that output class probabilities directly."""

from __future__ import annotations

import numpy as np

from src.metrics_v2 import end_to_end_metrics, gesture_metrics
from src.smoothing import causal_moving_average


def contiguous_groups(window_index: np.ndarray) -> np.ndarray:
    """Group id that changes wherever consecutive windows are not consecutive in time."""
    window_index = np.asarray(window_index)
    return np.concatenate([[0], np.cumsum(np.diff(window_index) != 1)])


def score_proba(
    y: np.ndarray, proba: np.ndarray, groups: np.ndarray, smoothing_window: int, n_classes: int
) -> dict[str, float]:
    """
    End-to-end and gesture-identification metrics for one person.

    `proba` is (n, n_classes) with column 0 = rest. It is smoothed causally over
    `smoothing_window` windows before the argmax. Gesture identification looks at
    active windows only and picks the best of columns 1.., so column 0 is ignored.
    """
    smoothed = causal_moving_average(proba, groups, smoothing_window)
    result = end_to_end_metrics(y, smoothed.argmax(axis = 1), n_classes)
    result.update(gesture_metrics(y, smoothed))
    return result
