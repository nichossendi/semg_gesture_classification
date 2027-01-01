import numpy as np
import pytest

from src.hierarchical import FlatClassifier, HierarchicalClassifier, ModelConfig

FAST = ModelConfig(max_iter = 25, source_stride = 1, rest_keep_fraction = 0.5, calibration_weight = 20.0)


def _person(rng, offset, n_per_class = 300):
    """3 classes (rest + 2 gestures) in 4 features; `offset` shifts the whole person."""
    centres = np.array([[0, 0, 0, 0], [3, 0, 0, 0], [0, 3, 0, 0]], dtype = float)
    y = np.repeat(np.arange(3), n_per_class)
    X = centres[y] + offset + rng.normal(size = (len(y), 4))
    return X.astype(np.float32), y


def test_probabilities_are_valid_and_shaped_correctly():
    rng = np.random.default_rng(0)
    X, y = _person(rng, 0.0)
    for model in (HierarchicalClassifier(3, FAST), FlatClassifier(3, FAST)):
        proba = model.fit(X, y).predict_proba(X)
        assert proba.shape == (len(X), 3)
        assert np.allclose(proba.sum(axis = 1), 1.0, atol = 1e-6)


def test_hierarchical_learns_the_simple_problem():
    rng = np.random.default_rng(1)
    X, y = _person(rng, 0.0)
    Xt, yt = _person(rng, 0.0)
    model = HierarchicalClassifier(3, FAST).fit(X, y)
    assert np.mean(model.predict_proba(Xt).argmax(axis = 1) == yt) > 0.85


def test_calibration_data_moves_the_model_toward_the_new_person():
    rng = np.random.default_rng(2)
    Xs, ys = _person(rng, 0.0)
    X_new, y_new = _person(rng, np.array([2.5, -2.5, 2.5, -2.5]))   # a strongly shifted person
    X_cal, y_cal = X_new[::10], y_new[::10]
    Xt, yt = _person(rng, np.array([2.5, -2.5, 2.5, -2.5]))
    plain = HierarchicalClassifier(3, FAST).fit(Xs, ys)
    adapted = HierarchicalClassifier(3, FAST).fit(Xs, ys, X_cal, y_cal)
    plain_acc = np.mean(plain.predict_proba(Xt).argmax(axis = 1) == yt)
    adapted_acc = np.mean(adapted.predict_proba(Xt).argmax(axis = 1) == yt)
    assert adapted_acc > plain_acc + 0.1


def test_missing_source_class_is_rejected():
    rng = np.random.default_rng(3)
    X, y = _person(rng, 0.0)
    with pytest.raises(ValueError, match="no windows for class"):
        HierarchicalClassifier(3, FAST).fit(X[y != 2], y[y != 2])


def test_calibration_arguments_must_come_together():
    rng = np.random.default_rng(4)
    X, y = _person(rng, 0.0)
    with pytest.raises(ValueError, match="both be given"):
        HierarchicalClassifier(3, FAST).fit(X, y, X_calibration = X[:5])


def test_predicting_before_fitting_fails_clearly():
    with pytest.raises(RuntimeError, match="fit"):
        HierarchicalClassifier(3, FAST).predict_proba(np.zeros((2, 4)))


def test_model_config_ignores_unrelated_config_keys_and_validates():
    cfg = ModelConfig.from_config({"max_iter": 10, "smoothing_window": 5})
    assert cfg.max_iter == 10
    with pytest.raises(ValueError):
        ModelConfig(rest_keep_fraction = 0.0)
