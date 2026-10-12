"""
Tests for src.cnn_dataset, built against a small synthetic
windows_emg.npy, not the real ~1.5GB file.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.cnn_dataset import EMGWindowDataset, compute_channel_stats

@pytest.fixture
def synthetic_emg(tmp_path):
    rng = np.random.default_rng(0)
    n_windows, window_samples, n_channels = 50, 20, 10
    emg = rng.normal(loc = 5.0, scale = 2.0, size = (n_windows, window_samples, n_channels)).astype(np.float64)
    path = tmp_path / "windows_emg.npy"
    np.save(path, emg)
    return path, emg

def test_compute_channel_stats_matches_direct_computation(synthetic_emg):
    path, emg = synthetic_emg
    indices = np.arange(emg.shape[0])
    mean, std = compute_channel_stats(path, indices, chunk_size=7)  # chunk_size does not evenly divide 50 on purpose

    expected_mean = emg.mean(axis = (0, 1))
    expected_std = emg.std(axis = (0, 1))
    np.testing.assert_allclose(mean, expected_mean, rtol = 1e-5)
    np.testing.assert_allclose(std, expected_std, rtol = 1e-5)

def test_compute_channel_stats_rejects_empty_indices(synthetic_emg):
    path, _ = synthetic_emg
    with pytest.raises(ValueError, match = "empty"):
        compute_channel_stats(path, np.array([], dtype = np.int64))

def test_dataset_item_shape_and_dtype(synthetic_emg):
    path, emg = synthetic_emg
    indices = np.arange(emg.shape[0])
    labels = np.zeros(emg.shape[0], dtype = np.int64)
    dataset = EMGWindowDataset(path, indices, labels)

    x, y = dataset[0]
    assert x.shape == (10, 20)  # (n_channels, window_samples), transposed from storage order
    assert x.dtype == torch.float32
    assert y.dtype == torch.int64
    assert len(dataset) == emg.shape[0]

def test_dataset_normalization_is_correct(synthetic_emg):
    path, emg = synthetic_emg
    indices = np.arange(emg.shape[0])
    labels = np.zeros(emg.shape[0], dtype = np.int64)
    mean, std = compute_channel_stats(path, indices)
    dataset = EMGWindowDataset(path, indices, labels, channel_mean = mean, channel_std = std)

    x, _ = dataset[3]
    # x is (n_channels, window_samples); manually normalize window 3 the
    # same way and compare, channel by channel.
    raw_window = emg[3]  # (window_samples, n_channels)
    expected = ((raw_window - mean) / std).T
    np.testing.assert_allclose(x.numpy(), expected, rtol = 1e-4, atol = 1e-5)

def test_dataset_respects_index_selection_not_position(synthetic_emg):
    """
    indices picks specific rows of the underlying array, item 0 of the
    dataset should be row `indices[0]` of windows_emg.npy, not row 0.
    """
    path, emg = synthetic_emg
    indices = np.array([49, 10, 0])  # deliberately out of order, non-contiguous
    labels = np.array([7, 8, 9], dtype = np.int64)
    dataset = EMGWindowDataset(path, indices, labels)

    x0, y0 = dataset[0]
    expected_row = emg[49].T  # row 49, transposed to (n_channels, window_samples)
    np.testing.assert_allclose(x0.numpy(), expected_row, rtol = 1e-5)
    assert y0.item() == 7

def test_dataset_rejects_mismatched_lengths(synthetic_emg):
    path, emg = synthetic_emg
    indices = np.arange(emg.shape[0])
    labels = np.zeros(emg.shape[0] - 1, dtype = np.int64)
    with pytest.raises(ValueError, match = "same length"):
        EMGWindowDataset(path, indices, labels)

def test_dataset_rejects_empty_indices(synthetic_emg):
    path, _ = synthetic_emg
    with pytest.raises(ValueError, match = "empty"):
        EMGWindowDataset(path, np.array([], dtype = np.int64), np.array([], dtype = np.int64))

def test_dataset_rejects_nonpositive_std(synthetic_emg):
    path, emg = synthetic_emg
    indices = np.arange(emg.shape[0])
    labels = np.zeros(emg.shape[0], dtype = np.int64)
    bad_std = np.ones(emg.shape[2], dtype = np.float32)
    bad_std[2] = 0.0
    with pytest.raises(ValueError, match = "non-positive"):
        EMGWindowDataset(path, indices, labels, channel_mean = np.zeros(emg.shape[2]), channel_std = bad_std)

def test_dataset_rejects_mean_without_std(synthetic_emg):
    path, emg = synthetic_emg
    indices = np.arange(emg.shape[0])
    labels = np.zeros(emg.shape[0], dtype = np.int64)
    with pytest.raises(ValueError, match = "both be given or both omitted"):
        EMGWindowDataset(path, indices, labels, channel_mean = np.zeros(emg.shape[2]))