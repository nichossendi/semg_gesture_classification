"""CNN rung, network part: needs PyTorch (the whole file is skipped without it)."""

import numpy as np
import pytest

from src.cnn_v2 import CNNConfig

torch = pytest.importorskip("torch")

from src.cnn_v2 import CNNClassifier  # noqa: E402


def synthetic(n_per_class = 60, n_classes = 3, seed = 0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), n_per_class)
    X = rng.random((len(y), 10, 20)).astype(np.float32) * 0.2
    for label in range(n_classes):                  # each class lights up its own channel
        X[y == label, label, :] += 1.0
    return X, y, np.ones(len(y), dtype = np.float32)


FAST = CNNConfig(pretrain_epochs = 6, finetune_epochs = 2, batch_size = 32, device = "cpu")


def test_pretraining_learns_an_easy_problem():
    X, y, w = synthetic()
    model = CNNClassifier(3, FAST).fit(X, y, w)
    assert model.pretrain_history[-1] < model.pretrain_history[0]
    assert (model.predict_proba(X).argmax(axis = 1) == y).mean() > 0.9


def test_predict_proba_rows_sum_to_one():
    X, y, w = synthetic()
    proba = CNNClassifier(3, FAST).fit(X, y, w).predict_proba(X)
    assert proba.shape == (len(y), 3)
    np.testing.assert_allclose(proba.sum(axis = 1), 1.0, atol = 1e-5)


def test_adapt_returns_a_new_model_and_leaves_the_base_unchanged():
    X, y, w = synthetic()
    base = CNNClassifier(3, FAST).fit(X, y, w)
    before = base.predict_proba(X)
    child = base.adapt(X[:30], y[:30])
    assert child is not base
    np.testing.assert_allclose(base.predict_proba(X), before, atol = 1e-6)
    assert child.finetune_history


def test_head_scope_leaves_the_feature_layers_alone():
    X, y, w = synthetic()
    cfg = CNNConfig(pretrain_epochs = 2, finetune_epochs = 2, batch_size = 32, device = "cpu", finetune_scope = "head")
    base = CNNClassifier(3, cfg).fit(X, y, w)
    child = base.adapt(X[:30], y[:30])
    for before, after in zip(base._model.features.state_dict().values(), child._model.features.state_dict().values()):
        assert torch.equal(before, after)
    assert not torch.equal(base._model.classifier[-1].weight, child._model.classifier[-1].weight)


def test_batch_norm_statistics_are_frozen_in_fine_tuning():
    X, y, w = synthetic()
    base = CNNClassifier(3, FAST).fit(X, y, w)
    child = base.adapt(X[:30] * 3.0, y[:30])        # a very different person
    assert torch.equal(base._model.features[1].running_mean, child._model.features[1].running_mean)


def test_fit_rejects_missing_class_and_adapt_before_fit():
    X, y, w = synthetic()
    with pytest.raises(ValueError):
        CNNClassifier(4, FAST).fit(X, y, w)
    with pytest.raises(RuntimeError):
        CNNClassifier(3, FAST).adapt(X[:5], y[:5])
