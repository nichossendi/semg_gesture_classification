import numpy as np
import pytest

from src.metrics_v2 import end_to_end_metrics
from src.scoring_v2 import contiguous_groups, score_proba


def test_groups_split_where_windows_are_not_consecutive():
    assert contiguous_groups(np.array([5, 6, 7, 20, 21, 40])).tolist() == [0, 0, 0, 1, 1, 2]


def test_window_one_matches_plain_argmax():
    rng = np.random.default_rng(0)
    proba = rng.random((60, 4))
    y = rng.integers(0, 4, 60)
    result = score_proba(y, proba, np.zeros(60, dtype = int), 1, 4)
    expected = end_to_end_metrics(y, proba.argmax(axis = 1), 4)
    assert result["macro_f1"] == pytest.approx(expected["macro_f1"])


def test_smoothing_removes_a_single_window_blip():
    y = np.ones(20, dtype = int)                     # one steady gesture
    proba = np.tile([0.1, 0.8, 0.1], (20, 1))
    proba[10] = [0.1, 0.1, 0.8]                      # one window says gesture 2
    groups = np.zeros(20, dtype = int)
    raw = score_proba(y, proba, groups, 1, 3)
    smooth = score_proba(y, proba, groups, 5, 3)
    assert raw["gesture_accuracy"] == pytest.approx(0.95)
    assert smooth["gesture_accuracy"] == pytest.approx(1.0)
