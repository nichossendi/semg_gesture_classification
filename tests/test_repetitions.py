import numpy as np
import pytest

from src.repetitions import assign_rest_repetitions, repetition_at_window


def test_repetition_at_window_reads_the_row_value():
    by_row = np.array([0, 0, 1, 1, 1, 0, 2, 2])
    result = repetition_at_window(by_row, np.array([2, 6]), np.array([4, 7]))
    assert result.tolist() == [1, 2]


def test_repetition_at_window_rejects_a_window_spanning_two_repetitions():
    by_row = np.array([1, 1, 2, 2])
    with pytest.raises(ValueError, match="different rerepetition"):
        repetition_at_window(by_row, np.array([0]), np.array([3]))


def test_rest_takes_the_preceding_active_repetition():
    subject = np.array([1] * 7)
    exercise = np.array([2] * 7)
    raw = np.array([0, 1, 1, 0, 0, 2, 0])
    assert assign_rest_repetitions(subject, exercise, raw).tolist() == [1, 1, 1, 1, 1, 2, 2]


def test_leading_rest_takes_the_first_following_repetition():
    result = assign_rest_repetitions(np.ones(4), np.full(4, 2), np.array([0, 0, 3, 3]))
    assert result.tolist() == [3, 3, 3, 3]


def test_rest_never_borrows_across_subjects_or_exercises():
    subject = np.array([1, 1, 1, 2, 2, 2])
    exercise = np.array([2, 2, 3, 3, 3, 3])
    raw = np.array([4, 0, 0, 0, 5, 0])
    # group (1, 2): [4, 0] -> 4 4 ; group (1, 3): [0] has no active run -> error
    with pytest.raises(ValueError, match="no active run"):
        assign_rest_repetitions(subject, exercise, raw)


def test_groups_are_filled_independently():
    subject = np.array([1, 1, 2, 2])
    exercise = np.array([2, 2, 2, 2])
    raw = np.array([4, 0, 0, 7])
    assert assign_rest_repetitions(subject, exercise, raw).tolist() == [4, 4, 7, 7]


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="same length"):
        assign_rest_repetitions(np.ones(3), np.ones(2), np.ones(3))
