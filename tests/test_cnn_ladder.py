"""The CNN ladder's fold logic, tested with a stand-in classifier (no PyTorch needed)."""

import numpy as np
import pytest

from src.calibration import CalibrationProtocol
from src.cnn_ladder import run_fold
from src.hierarchical import ModelConfig
from src.v2_data import V2Arrays

N_CLASSES = 3


def make_data(n_subjects = 4, per_rep = 12):
    """Each subject: 10 repetitions x (rest, gesture 1, gesture 2) x per_rep consecutive windows."""
    y, subject, repetition, window_index = [], [], [], []
    row = 0
    for s in range(1, n_subjects + 1):
        for rep in range(1, 11):
            for label in (0, 1, 0, 2):
                for _ in range(per_rep):
                    y.append(label); subject.append(s); repetition.append(rep); window_index.append(row); row += 1
    n = len(y)
    return V2Arrays(
        X = np.zeros((n, 1), dtype = np.float32), y = np.array(y), subject = np.array(subject),
        repetition = np.array(repetition), window_index = np.array(window_index),
        class_names = ["rest", "g1", "g2"],
    )


class Recorder:
    """Stand-in classifier: remembers which window ids it was trained on, predicts from the label cue."""
    fits, adapts = [], []

    def fit(self, windows, y, weight):
        Recorder.fits.append(windows[:, 0, 0].astype(int).tolist())
        self.base = True
        return self

    def adapt(self, windows, y):
        Recorder.adapts.append(windows[:, 0, 0].astype(int).tolist())
        return self

    def predict_proba(self, windows):
        proba = np.full((len(windows), N_CLASSES), 0.1)
        proba[np.arange(len(windows)), windows[:, 1, 0].astype(int)] = 0.8   # channel 1 carries the true label
        return proba


@pytest.fixture(autouse = True)
def clear_recorder():
    Recorder.fits, Recorder.adapts = [], []


def run(data, ks = (1, 3), **kwargs):
    source = np.flatnonzero(np.isin(data.subject, [1, 2, 3]))
    target = np.flatnonzero(data.subject == 4)

    def load(rows):
        out = np.zeros((len(rows), 2, 4), dtype = np.float32)
        out[:, 0, 0] = rows                        # window id
        out[:, 1, 0] = data.y[np.searchsorted(data.window_index, rows)]
        return out

    protocol = CalibrationProtocol((2, 5, 10), (1, 3, 4, 6, 7, 8, 9))
    return run_fold(
        data = data, source = source, target = target, protocol = protocol, ks = ks,
        model_config = ModelConfig(source_stride = 2, rest_keep_fraction = 0.5), smoothing_window = 3,
        n_classes = N_CLASSES, make_classifier = Recorder, load_windows = load, **kwargs,
    )


def test_rungs_and_perfect_cue_scores():
    results = run(make_data())
    assert set(results) == {"cnn_zero_shot", "cnn_calibrated_k1", "cnn_calibrated_k3"}
    assert results["cnn_calibrated_k3"][4]["gesture_accuracy"] == pytest.approx(1.0)


def test_pretraining_never_sees_the_target_person():
    data = make_data()
    run(data)
    seen = np.array(Recorder.fits[0])
    assert set(data.subject[np.searchsorted(data.window_index, seen)].tolist()) == {1, 2, 3}


def test_calibration_uses_only_calibration_repetitions_of_the_target():
    data = make_data()
    run(data, ks = (3,))
    seen = np.array(Recorder.adapts[0])
    rows = np.searchsorted(data.window_index, seen)
    assert set(data.subject[rows].tolist()) == {4}
    assert set(data.repetition[rows].tolist()) == {1, 3, 4}


def test_calibration_grows_with_k():
    run(make_data(), ks = (1, 3))
    assert len(Recorder.adapts[1]) == 3 * len(Recorder.adapts[0])


def test_overlapping_people_are_refused():
    data = make_data()
    with pytest.raises(ValueError):
        run_fold(
            data = data, source = np.arange(len(data.y)), target = np.flatnonzero(data.subject == 4),
            protocol = CalibrationProtocol((2, 5, 10), (1, 3)), ks = (1,), model_config = ModelConfig(),
            smoothing_window = 3, n_classes = N_CLASSES, make_classifier = Recorder, load_windows = lambda r: r,
        )


def test_only_first_subject_option():
    data = make_data(n_subjects = 5)
    source = np.flatnonzero(np.isin(data.subject, [1, 2, 3]))
    target = np.flatnonzero(np.isin(data.subject, [4, 5]))

    def load(rows):
        out = np.zeros((len(rows), 2, 4), dtype = np.float32)
        out[:, 0, 0] = rows
        out[:, 1, 0] = data.y[np.searchsorted(data.window_index, rows)]
        return out

    results = run_fold(
        data = data, source = source, target = target, protocol = CalibrationProtocol((2, 5, 10), (1, 3, 4)),
        ks = (1,), model_config = ModelConfig(source_stride = 2, rest_keep_fraction = 0.5), smoothing_window = 3,
        n_classes = N_CLASSES, make_classifier = Recorder, load_windows = load, only_first_subject = True,
    )
    assert set(results["cnn_zero_shot"]) == {4}
