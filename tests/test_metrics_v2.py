import numpy as np
import pytest

from src.metrics_v2 import end_to_end_metrics, gesture_metrics


def test_accuracy_can_look_great_while_macro_f1_does_not():
    y_true = np.array([0] * 90 + [1] * 5 + [2] * 5)
    y_pred = np.zeros(100, dtype = int)  # always answers rest
    result = end_to_end_metrics(y_true, y_pred, 3)
    assert result["accuracy"] == pytest.approx(0.9)
    assert result["balanced_accuracy"] == pytest.approx(1 / 3)
    assert result["macro_f1"] < 0.35


def test_perfect_predictions_score_one():
    y = np.array([0, 1, 2, 0, 1, 2])
    result = end_to_end_metrics(y, y, 3)
    assert result == {"accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0}


def test_a_class_never_predicted_counts_as_zero_f1():
    y_true = np.array([0, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1])
    assert end_to_end_metrics(y_true, y_pred, 3)["macro_f1"] < 0.6


def test_gesture_metrics_ignore_rest_windows_and_the_rest_column():
    y_true = np.array([0, 0, 1, 2, 2])
    proba = np.array(
        [
            [0.0, 0.9, 0.1],   # rest window, ignored
            [0.0, 0.1, 0.9],   # rest window, ignored
            [0.9, 0.5, 0.4],   # true 1, the huge rest column must not win
            [0.0, 0.2, 0.8],   # true 2, correct
            [0.0, 0.7, 0.3],   # true 2, wrong
        ]
    )
    result = gesture_metrics(y_true, proba)
    assert result["gesture_accuracy"] == pytest.approx(2 / 3)


def test_gesture_metrics_need_active_windows():
    with pytest.raises(ValueError, match="No active"):
        gesture_metrics(np.zeros(3, dtype = int), np.ones((3, 3)))
