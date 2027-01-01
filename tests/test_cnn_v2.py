"""CNN rung: settings, window loading and source selection (no PyTorch needed)."""

import numpy as np
import pytest

from src.cnn_v2 import CNNConfig, channel_statistics, load_windows, thinned_source
from src.hierarchical import ModelConfig


def test_config_defaults_and_validation():
    assert CNNConfig().finetune_scope == "all"
    for bad in ({"finetune_scope": "middle"}, {"pretrain_epochs": 0}, {"batch_size": 1}, {"finetune_lr": 0.0}):
        with pytest.raises(ValueError):
            CNNConfig(**bad)


def test_from_config_ignores_protocol_keys_but_rejects_typos():
    cfg = CNNConfig.from_config({"finetune_lr": 0.01, "test_rule": {"k": 5}, "search_grid": {}})
    assert cfg.finetune_lr == 0.01
    with pytest.raises(ValueError):
        CNNConfig.from_config({"finetune_lrr": 0.01})


@pytest.fixture
def emg_file(tmp_path):
    array = np.arange(30 * 20 * 10, dtype = np.float64).reshape(30, 20, 10)
    path = tmp_path / "windows_emg.npy"
    np.save(path, array)
    return path, array


def test_load_windows_is_channels_first_and_keeps_requested_order(emg_file):
    path, array = emg_file
    rows = np.array([7, 2, 25, 2])
    out = load_windows(path, rows, chunk_size = 3)
    assert out.shape == (4, 10, 20) and out.dtype == np.float32
    for position, row in enumerate(rows):
        np.testing.assert_array_equal(out[position], array[row].T.astype(np.float32))


def test_load_windows_rejects_out_of_range(emg_file):
    with pytest.raises(IndexError):
        load_windows(emg_file[0], np.array([30]))


def test_channel_statistics_shape_and_zero_variance():
    windows = np.random.default_rng(0).random((8, 10, 20)).astype(np.float32)
    mean, std = channel_statistics(windows)
    assert mean.shape == std.shape == (1, 10, 1)
    windows[:, 3, :] = 1.0
    with pytest.raises(ValueError):
        channel_statistics(windows)


def test_thinned_source_matches_the_selection_rule(emg_file):
    path, array = emg_file
    y = np.array([0, 1, 2] * 10)
    windows, labels, weight = thinned_source(path, np.arange(30), y, ModelConfig(source_stride = 3, rest_keep_fraction = 1.0))
    assert len(windows) == len(labels) == len(weight) == 10
    assert set(weight.tolist()) == {1.0}
