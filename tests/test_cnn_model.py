"""Tests for src.cnn_model."""

from __future__ import annotations

import pytest
import torch

from src.cnn_model import SEMGCNN, count_parameters

def test_forward_output_shape():
    model = SEMGCNN(n_channels = 10, n_classes = 41)
    x = torch.randn(8, 10, 20)
    out = model(x)
    assert out.shape == (8, 41)

def test_forward_handles_batch_size_one_in_eval_mode():
    model = SEMGCNN(n_channels = 10, n_classes = 41)
    model.eval()
    out = model(torch.randn(1, 10, 20))
    assert out.shape == (1, 41)

def test_forward_handles_batch_size_one_in_train_mode():
    """
    Verified directly during development that this architecture's
    BatchNorm1d layers do not require batch size > 1: every one sits
    before the final length-1 global-average-pool, so there is always more
    than one spatial position to compute statistics over. This test pins
    that behavior down so a future architecture change that breaks it
    (e.g. moving a BatchNorm to after the pool) gets caught here instead
    of surfacing as an intermittent crash during real training.
    """
    model = SEMGCNN(n_channels = 10, n_classes = 5)
    model.train()
    out = model(torch.randn(1, 10, 20))
    assert out.shape == (1, 5)

def test_forward_rejects_wrong_ndim():
    model = SEMGCNN(n_channels = 10, n_classes = 41)
    with pytest.raises(ValueError, match = "batch, n_channels, window_samples"):
        model(torch.randn(8, 20))

@pytest.mark.parametrize("n_channels,n_classes", [(0, 41), (10, 0), (-1, 41)])
def test_constructor_rejects_nonpositive_dims(n_channels, n_classes):
    with pytest.raises(ValueError):
        SEMGCNN(n_channels = n_channels, n_classes = n_classes)

@pytest.mark.parametrize("dropout", [-0.1, 1.0, 1.5])
def test_constructor_rejects_invalid_dropout(dropout):
    with pytest.raises(ValueError, match = "dropout"):
        SEMGCNN(n_channels = 10, n_classes = 41, dropout = dropout)

def test_works_at_a_different_window_length():
    """
    The window size (20 samples) is a previous decision, not hardcoded
    into the architecture. AdaptiveAvgPool1d(pool_positions) at the end
    means the classifier head does not depend on exactly how long the
    input is, for the default pool_positions = 1.
    """
    model = SEMGCNN(n_channels = 10, n_classes = 41)
    out = model(torch.randn(4, 10, 32))
    assert out.shape == (4, 41)

def test_count_parameters_matches_manual_sum():
    model = SEMGCNN(n_channels = 10, n_classes = 41)
    manual_sum = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count_parameters(model) == manual_sum
    assert count_parameters(model) > 0

def test_pool_positions_greater_than_one_output_shape():
    """
    pool_positions = 5 is the fully-flattened case at this project's
    window size (20 samples -> 5 after the two max-pools), no timing
    information averaged away at all, as opposed to the default
    pool_positions = 1 (full global average pooling).
    """
    model = SEMGCNN(n_channels = 10, n_classes = 41, pool_positions = 5)
    out = model(torch.randn(8, 10, 20))
    assert out.shape == (8, 41)

def test_pool_positions_changes_classifier_size_as_expected():
    model_1 = SEMGCNN(n_channels = 10, n_classes = 41, pool_positions = 1)
    model_5 = SEMGCNN(n_channels = 10, n_classes = 41, pool_positions = 5)
    # Only the final Linear layer's input width should differ (128 vs
    # 128*5), everything upstream (the conv/BN/pool feature extractor)
    # is identical regardless of pool_positions.
    assert count_parameters(model_5) - count_parameters(model_1) == (128 * 5 - 128) * 41

def test_pool_positions_also_works_at_a_different_window_length():
    """
    AdaptiveAvgPool1d(pool_positions) always outputs exactly
    pool_positions positions regardless of input length, unlike a
    hardcoded Flatten, which would silently break if window_samples ever
    changed. pool_positions = 2 is used here (not 5) because it stays valid
    even at the shorter window length below (8 -> 4 -> 2 after the two
    max-pools), where pool_positions = 5 would not.
    """
    model = SEMGCNN(n_channels = 10, n_classes = 41, pool_positions = 2)
    out_20 = model(torch.randn(4, 10, 20))
    out_8 = model(torch.randn(4, 10, 8))
    assert out_20.shape == (4, 41)
    assert out_8.shape == (4, 41)

def test_pool_positions_rejects_nonpositive():
    with pytest.raises(ValueError, match = "pool_positions"):
        SEMGCNN(n_channels = 10, n_classes = 41, pool_positions = 0)