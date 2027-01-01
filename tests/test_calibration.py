import numpy as np
import pytest

from src.calibration import CalibrationProtocol

PROTOCOL = CalibrationProtocol(evaluation_repetitions = (2, 5, 10), calibration_order = (1, 3, 4, 6, 7, 8, 9))


def test_calibration_repetitions_follow_the_fixed_order():
    assert PROTOCOL.calibration_repetitions(0) == ()
    assert PROTOCOL.calibration_repetitions(3) == (1, 3, 4)


def test_masks_are_disjoint_and_cover_the_expected_repetitions():
    repetition = np.arange(1, 11)
    calibration, evaluation = PROTOCOL.masks(repetition, 3)
    assert repetition[calibration].tolist() == [1, 3, 4]
    assert repetition[evaluation].tolist() == [2, 5, 10]
    assert not np.any(calibration & evaluation)


def test_overlapping_roles_are_rejected_at_construction():
    with pytest.raises(ValueError, match="both calibration and evaluation"):
        CalibrationProtocol(evaluation_repetitions = (2, 3), calibration_order = (1, 3))


def test_duplicate_repetitions_are_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        CalibrationProtocol(evaluation_repetitions = (2, 2), calibration_order = (1,))


def test_k_out_of_range_is_rejected():
    with pytest.raises(ValueError, match="between 0 and"):
        PROTOCOL.calibration_repetitions(8)


def test_from_config_reads_the_v2_section():
    config = {"evaluation_repetitions": [2, 5, 10], "calibration_repetition_order": [1, 3, 4]}
    assert CalibrationProtocol.from_config(config).calibration_order == (1, 3, 4)
