"""
PyTorch dataset for raw sEMG windows, backed by a memory-mapped array.

windows_emg.npy holds the full windowed dataset, ~1.89M windows
x 20 samples x 10 channels, ~1.5GB as float64, saved once by
scripts/run_windowing.py. Loading it with mmap_mode = "r" means the OS
pages data in from disk on demand instead of this process holding the
whole array in RAM, which matters because a CNN training run also needs
RAM for the model, optimizer state, and batches, on the same laptop that
produced this file.

A memmap opened in the main process and then handed to DataLoader worker
processes (num_workers > 0) does not reliably survive the fork/pickle
boundary across platforms, rather than depend on that, this dataset
opens its own memmap lazily, the first time __getitem__ runs in a given
process. Each DataLoader worker therefore opens an independent memmap on
first use, which is the standard safe pattern for this failure mode.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

class EMGWindowDataset(Dataset):
    """
    One sample = one raw EMG window, selected by position into the
    shared windows_emg.npy array.

    `indices` and `labels` describe which rows of windows_emg.npy belong
    to this dataset (e.g. the train split) and what each one's integer
    class label is, produced by scripts/prepare_cnn_splits.py, never
    re-derived here. Optional per-channel `channel_mean`/`channel_std`
    apply z-score normalization, pass statistics computed from TRAIN
    windows only (compute_channel_stats below) to every split, the same
    fit-on-train-only discipline used for StandardScaler in every
    classical baseline in this project.
    """

    def __init__(
        self,
        emg_path: str | Path,
        indices: np.ndarray,
        labels: np.ndarray,
        *,
        channel_mean: np.ndarray | None = None,
        channel_std: np.ndarray | None = None,
    ) -> None:
        if len(indices) != len(labels):
            raise ValueError(
                f"indices ({len(indices)}) and labels ({len(labels)}) must be "
                "the same length, they are supposed to describe the same "
                "windows, row for row."
            )
        if len(indices) == 0:
            raise ValueError("indices is empty, this split would produce a dataset with zero samples.")

        self._emg_path = Path(emg_path)
        if not self._emg_path.exists():
            raise FileNotFoundError(f"{self._emg_path} does not exist.")
        self._indices = np.asarray(indices, dtype = np.int64)
        self._labels = np.asarray(labels, dtype = np.int64)
        self._emg: np.ndarray | None = None  # opened lazily, per-process

        if (channel_mean is None) != (channel_std is None):
            raise ValueError("channel_mean and channel_std must both be given or both omitted.")
        self._channel_mean = None if channel_mean is None else np.asarray(channel_mean, dtype = np.float32)
        self._channel_std = None if channel_std is None else np.asarray(channel_std, dtype = np.float32)
        if self._channel_std is not None and np.any(self._channel_std <= 0):
            raise ValueError(
                "channel_std has a non-positive entry, normalizing by it would "
                "divide by zero or invert sign. Check the channel-stats computation "
                "(likely a channel with zero variance in the train split)."
            )

    def __len__(self) -> int:
        return len(self._indices)

    def _emg_array(self) -> np.ndarray:
        if self._emg is None:
            self._emg = np.load(self._emg_path, mmap_mode = "r")
        return self._emg

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        emg_array = self._emg_array()
        window_index = int(self._indices[position])
        # Copy out of the memmap now (not a view into it), so later
        # normalization and the tensor handed to a DataLoader worker's
        # IPC never touch the mmap'd file again.
        window = np.array(emg_array[window_index], dtype = np.float32)  # (window_samples, n_channels)

        if self._channel_mean is not None:
            window = (window - self._channel_mean) / self._channel_std  # broadcasts over n_channels

        # Conv1d expects (channels, length); the stored array is
        # (length, channels), matching windows.py's (window_samples,
        # n_channels) convention, not a CNN-specific one.
        window = np.transpose(window, (1, 0)).copy()  # (n_channels, window_samples)

        return torch.from_numpy(window), torch.tensor(self._labels[position], dtype = torch.long)

def compute_channel_stats(
    emg_path: str | Path, indices: np.ndarray, *, chunk_size: int = 50_000
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-channel mean and std over the given windows, computed in chunks
    so the full split never has to be loaded into memory at once.

    Must be called with TRAIN indices only, fitting normalization
    statistics on validation/test/holdout windows would leak information
    across the subject-independent split, exactly the leakage
    StandardScaler's fit-on-train-only discipline already guards against
    in every classical baseline.

    Statistics pool over both the window and sample dimensions (every
    timestep of every window counts as one observation per channel), not
    per-window, matching how the resulting mean/std will be applied in
    EMGWindowDataset.__getitem__ (per-timestep normalization).
    """
    emg = np.load(emg_path, mmap_mode = "r")
    if emg.ndim != 3:
        raise ValueError(f"Expected a (n_windows, window_samples, n_channels) array, got shape {emg.shape}.")
    n_channels = emg.shape[2]

    sorted_indices = np.sort(np.asarray(indices, dtype = np.int64))  # more sequential disk access than random order
    count = 0
    channel_sum = np.zeros(n_channels, dtype = np.float64)
    channel_sumsq = np.zeros(n_channels, dtype = np.float64)

    for start in range(0, len(sorted_indices), chunk_size):
        chunk_idx = sorted_indices[start : start + chunk_size]
        chunk = np.asarray(emg[chunk_idx], dtype = np.float64)  # (chunk, window_samples, n_channels)
        channel_sum += chunk.sum(axis = (0, 1))
        channel_sumsq += (chunk**2).sum(axis = (0, 1))
        count += chunk.shape[0] * chunk.shape[1]

    if count == 0:
        raise ValueError("No samples to compute statistics from (empty indices).")

    mean = channel_sum / count
    variance = channel_sumsq / count - mean**2
    # Variance computed this way (E[X^2] - E[X]^2) can go slightly
    # negative for a near-zero-variance channel purely from floating-
    # point cancellation, not a real negative variance. Clip rather
    # than let a tiny negative propagate into sqrt() as NaN.
    variance = np.maximum(variance, 1e-12)
    std = np.sqrt(variance)
    return mean.astype(np.float32), std.astype(np.float32)