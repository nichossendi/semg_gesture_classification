"""
A small CNN rung for the v2 protocol: pre-train on other people, then fine-tune
on the new person's calibration repetitions.

Why this exists. The boosting models in v2 reach 0.896 gesture accuracy but only
0.755 end-to-end macro-F1 on the test subjects (reports/V2_RESULTS.md). The open
question is whether a network that learns its own features from the raw window,
and adapts to the new person by gradient steps, closes that gap. Nothing here
assumes it will.

Same task, same rules as the boosting rung:
  * 8 gestures + rest, 9 classes, the same vocabulary from config.yaml.
  * Source windows are thinned by src.hierarchical.thin_source_indices (every 3rd
    window, rest kept at 10% and re-weighted x10), so both model families see the
    same training selection.
  * Calibration = the first k repetitions of each gesture of the new person.
    Scored on repetitions 2, 5, 10 only.
  * Same causal 5-window smoothing, same metrics (src.scoring_v2).

What differs from boosting, on purpose:
  * Input is the raw 10-channel x 20-sample window (v1's SEMGCNN), normalised per
    channel with statistics from the source windows only.
  * One 9-class softmax head (no explicit rest-vs-active stage).
  * Adaptation: a copy of the pre-trained network is fine-tuned on the
    calibration windows plus an equal-sized replay sample of source windows, so it
    does not forget what other people taught it. Batch-norm statistics are frozen
    during fine-tuning (a few thousand windows from one person are too few to
    re-estimate them reliably).

torch is imported lazily, so the configuration, window loading and everything
that does not train a network can be imported and tested without it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

# PyTorch must be imported before scikit-learn: with scikit-learn loaded first, CNN training
# segfaults in batch-norm on macOS/conda (scripts/diagnose_torch.py). OMP_NUM_THREADS=1 also avoids it.
try:
    import torch  # noqa: F401
except ImportError:
    pass

from src.hierarchical import ModelConfig, thin_source_indices

FINETUNE_SCOPES = ("all", "head")


@dataclass(frozen = True)
class CNNConfig:
    pretrain_epochs: int = 8
    batch_size: int = 512
    pretrain_lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    pool_positions: int = 1
    finetune_epochs: int = 5
    finetune_lr: float = 1e-4
    finetune_scope: str = "all"            # "all" = every layer, "head" = classifier layer only
    finetune_calibration_weight: float = 10.0
    replay_ratio: float = 1.0              # replay windows per calibration window
    seed: int = 0
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.finetune_scope not in FINETUNE_SCOPES:
            raise ValueError(f"finetune_scope must be one of {FINETUNE_SCOPES}, got {self.finetune_scope!r}.")
        if self.pretrain_epochs < 1 or self.finetune_epochs < 1:
            raise ValueError("Epoch counts must be at least 1.")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2 (batch norm needs more than one sample).")
        if self.pretrain_lr <= 0 or self.finetune_lr <= 0:
            raise ValueError("Learning rates must be positive.")
        if self.finetune_calibration_weight <= 0 or self.replay_ratio < 0:
            raise ValueError("finetune_calibration_weight must be positive and replay_ratio non-negative.")

    @classmethod
    def from_config(cls, cnn_config: dict) -> "CNNConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(cnn_config) - names - {"test_rule", "search_grid"}
        if unknown:
            raise ValueError(f"Unknown CNN setting(s): {sorted(unknown)}")
        return cls(**{key: value for key, value in cnn_config.items() if key in names})


def load_windows(emg_path: str | Path, window_index: np.ndarray, *, chunk_size: int = 50_000) -> np.ndarray:
    """
    Raw windows for the given rows of windows_emg.npy, as float32 (n, channels, samples).

    windows_emg.npy is (n_windows, samples, channels); the network wants channels
    first. Rows are read in sorted order (kinder to the disk) and put back in the
    order asked for.
    """
    window_index = np.asarray(window_index, dtype = np.int64)
    emg = np.load(emg_path, mmap_mode = "r")
    if emg.ndim != 3:
        raise ValueError(f"Expected a (n_windows, samples, channels) array, got shape {emg.shape}.")
    if len(window_index) and (window_index.min() < 0 or window_index.max() >= emg.shape[0]):
        raise IndexError("window_index is outside the windows array.")
    order = np.argsort(window_index, kind = "stable")
    out = np.empty((len(window_index), emg.shape[2], emg.shape[1]), dtype = np.float32)
    for start in range(0, len(order), chunk_size):
        take = order[start : start + chunk_size]
        block = np.asarray(emg[window_index[take]], dtype = np.float32)   # (m, samples, channels)
        out[take] = block.transpose(0, 2, 1)
    return out


def thinned_source(
    emg_path: str | Path, window_index: np.ndarray, y: np.ndarray, model_config: ModelConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the shared source-thinning rule, then read only the kept windows from disk."""
    keep, weight = thin_source_indices(y, model_config)
    return load_windows(emg_path, window_index[keep]), y[keep], weight


def channel_statistics(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over every window and sample, shape (1, channels, 1)."""
    mean = windows.mean(axis = (0, 2), keepdims = True)
    std = windows.std(axis = (0, 2), keepdims = True)
    if np.any(std <= 0):
        raise ValueError("A channel has zero variance in the source windows.")
    return mean.astype(np.float32), std.astype(np.float32)


def _resolve_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_epochs(
    model,
    X: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device,
    seed: int,
    parameters,
    frozen_features: bool,
) -> list[float]:
    """Weighted cross-entropy training; returns the mean weighted loss of each epoch."""
    import torch
    import torch.nn.functional as F

    optimizer = torch.optim.AdamW(parameters, lr = lr, weight_decay = weight_decay)
    # Batches are picked with numpy indexing and handed to torch one at a time. Indexing a
    # large torch tensor with a random index tensor segfaulted on macOS (conda, Python 3.13).
    X = np.ascontiguousarray(X, dtype = np.float32)
    y = np.asarray(y, dtype = np.int64)
    weight = np.asarray(weight, dtype = np.float32)
    rng = np.random.default_rng(seed)
    model.to(device)
    history = []
    for _ in range(epochs):
        model.train()
        # Batch-norm running statistics stay as pre-trained during fine-tuning.
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        if frozen_features:
            model.features.eval()
        order = rng.permutation(len(y))
        loss_sum, weight_sum = 0.0, 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            if len(batch) < 2:
                continue
            xb = torch.from_numpy(X[batch]).to(device)
            yb = torch.from_numpy(y[batch]).to(device)
            wb = torch.from_numpy(weight[batch]).to(device)
            optimizer.zero_grad(set_to_none = True)
            per_window = F.cross_entropy(model(xb), yb, reduction = "none")
            loss = (per_window * wb).sum() / wb.sum()
            loss.backward()
            optimizer.step()
            loss_sum += float((per_window * wb).sum().detach().cpu())
            weight_sum += float(wb.sum().detach().cpu())
        history.append(loss_sum / max(weight_sum, 1e-12))
    return history


class CNNClassifier:
    """Pre-train with fit(), personalise with adapt(), score with predict_proba()."""

    def __init__(self, n_classes: int, cnn_config: CNNConfig | None = None, *, n_channels: int = 10) -> None:
        if n_classes < 3:
            raise ValueError("Need rest plus at least two gestures (n_classes >= 3).")
        self.n_classes = n_classes
        self.n_channels = n_channels
        self.config = cnn_config or CNNConfig()
        self.pretrain_history: list[float] = []
        self.finetune_history: list[float] = []
        self._model = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._source: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None   # normalised windows, labels, weights

    def _normalise(self, windows: np.ndarray) -> np.ndarray:
        return ((windows - self._mean) / self._std).astype(np.float32)

    def fit(self, windows: np.ndarray, y: np.ndarray, weight: np.ndarray) -> "CNNClassifier":
        """Pre-train on (already thinned) source windows from other people."""
        import torch

        from src.cnn_model import SEMGCNN

        if windows.ndim != 3 or windows.shape[1] != self.n_channels:
            raise ValueError(f"windows must be (n, {self.n_channels}, samples), got {windows.shape}.")
        if not (len(windows) == len(y) == len(weight)):
            raise ValueError("windows, y and weight must have the same length.")
        missing = sorted(set(range(self.n_classes)) - set(np.unique(y).tolist()))
        if missing:
            raise ValueError(f"Source data has no windows for class(es) {missing}.")

        self._mean, self._std = channel_statistics(windows)
        X = self._normalise(windows)
        torch.manual_seed(self.config.seed)
        device = _resolve_device(self.config.device)
        self._model = SEMGCNN(
            self.n_channels, self.n_classes, dropout = self.config.dropout, pool_positions = self.config.pool_positions
        )
        self.pretrain_history = _run_epochs(
            self._model, X, y, weight,
            epochs = self.config.pretrain_epochs, lr = self.config.pretrain_lr,
            weight_decay = self.config.weight_decay, batch_size = self.config.batch_size,
            device = device, seed = self.config.seed,
            parameters = self._model.parameters(), frozen_features = False,
        )
        self._source = (X, np.asarray(y), np.asarray(weight, dtype = np.float32))
        return self

    def adapt(self, windows: np.ndarray, y: np.ndarray) -> "CNNClassifier":
        """A new classifier: this one fine-tuned on the new person's calibration windows."""
        if self._model is None or self._source is None:
            raise RuntimeError("fit() must be called before adapt().")
        if len(windows) != len(y):
            raise ValueError("windows and y must have the same length.")
        cfg = self.config
        X_source, y_source, w_source = self._source
        rng = np.random.default_rng(cfg.seed + len(y))
        n_replay = min(int(round(cfg.replay_ratio * len(y))), len(y_source))
        replay = rng.choice(len(y_source), size = n_replay, replace = False)

        X = np.concatenate([self._normalise(windows), X_source[replay]])
        labels = np.concatenate([np.asarray(y), y_source[replay]])
        weight = np.concatenate([np.full(len(y), cfg.finetune_calibration_weight, dtype = np.float32), w_source[replay]])

        child = copy.copy(self)
        child._model = copy.deepcopy(self._model)
        if cfg.finetune_scope == "head":
            for parameter in child._model.features.parameters():
                parameter.requires_grad_(False)
            parameters = list(child._model.classifier.parameters())
        else:
            parameters = list(child._model.parameters())
        child.finetune_history = _run_epochs(
            child._model, X, labels, weight,
            epochs = cfg.finetune_epochs, lr = cfg.finetune_lr, weight_decay = cfg.weight_decay,
            batch_size = cfg.batch_size, device = _resolve_device(cfg.device),
            seed = cfg.seed + 1, parameters = parameters, frozen_features = cfg.finetune_scope == "head",
        )
        return child

    def predict_proba(self, windows: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
        import torch

        if self._model is None:
            raise RuntimeError("fit() must be called before predicting.")
        device = _resolve_device(self.config.device)
        self._model.to(device).eval()
        X = self._normalise(windows)
        out = np.empty((len(X), self.n_classes), dtype = np.float64)
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                batch = torch.from_numpy(X[start : start + batch_size]).to(device)
                out[start : start + batch_size] = torch.softmax(self._model(batch), dim = 1).cpu().numpy()
        return out
