import numpy as np
import pytest

from src.smoothing import causal_moving_average


def test_window_one_is_identity():
    values = np.arange(6, dtype = float)
    assert np.array_equal(causal_moving_average(values, np.zeros(6), 1), values)


def test_uses_only_current_and_past_rows():
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    result = causal_moving_average(values, np.zeros(5), 3)
    assert result.tolist() == [1.0, 1.5, 2.0, 3.0, pytest.approx((3 + 4 + 100) / 3)]
    # changing a future value must not change an earlier output
    changed = values.copy()
    changed[4] = -5.0
    assert np.array_equal(causal_moving_average(changed, np.zeros(5), 3)[:4], result[:4])


def test_groups_do_not_leak_into_each_other():
    values = np.array([10.0, 10.0, 0.0, 0.0])
    groups = np.array([1, 1, 2, 2])
    assert causal_moving_average(values, groups, 4).tolist() == [10.0, 10.0, 0.0, 0.0]


def test_matrix_input_is_smoothed_column_by_column():
    values = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 4.0]])
    result = causal_moving_average(values, np.zeros(3), 2)
    assert result.tolist() == [[1.0, 0.0], [2.0, 0.0], [4.0, 2.0]]


def test_non_contiguous_group_is_rejected():
    with pytest.raises(ValueError, match="contiguous"):
        causal_moving_average(np.ones(3), np.array([1, 2, 1]), 2)


def test_bad_window_and_length_are_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        causal_moving_average(np.ones(3), np.zeros(3), 0)
    with pytest.raises(ValueError, match="same length"):
        causal_moving_average(np.ones(3), np.zeros(2), 2)
