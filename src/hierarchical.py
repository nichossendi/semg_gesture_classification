"""
Hierarchical (rest vs active, then which gesture) classifier with optional
per-user calibration, plus a flat single-stage counterpart for comparison.

Label convention: 0 = rest, 1..G = the G gestures of the chosen vocabulary.

Training data handling, identical for both models:
  * Source windows (other people) are thinned: every `source_stride`-th window is
    kept, because windows overlap by 75% and neighbours add little. Rest is then
    thinned again to `rest_keep_fraction` and re-weighted by its inverse, so the
    model still sees rest at its natural share.
  * Calibration windows (the new person) are kept whole and carry weight
    `calibration_weight`, so a few repetitions from the target person count for
    much more than the same number of windows from a stranger.
Early stopping is switched off on purpose: scikit-learn's default carves a
random validation fraction out of overlapping windows, which would make the
stopping point depend on near-duplicate neighbours.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass(frozen = True)
class ModelConfig:
    max_iter: int = 60
    learning_rate: float = 0.15
    max_leaf_nodes: int = 15
    source_stride: int = 3
    rest_keep_fraction: float = 0.1
    calibration_weight: float = 100.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.source_stride < 1:
            raise ValueError("source_stride must be at least 1.")
        if not 0.0 < self.rest_keep_fraction <= 1.0:
            raise ValueError("rest_keep_fraction must be in (0, 1].")
        if self.calibration_weight <= 0:
            raise ValueError("calibration_weight must be positive.")

    @classmethod
    def from_config(cls, model_config: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in model_config.items() if key in names})


def thin_source_indices(y_source: np.ndarray, config: ModelConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Which source windows to train on, and their weights.

    Every `source_stride`-th window is kept; rest is thinned again to
    `rest_keep_fraction` and re-weighted by its inverse. Shared by the boosting
    models and the CNN so both train on the same selection rule.
    """
    rng = np.random.default_rng(config.seed)
    keep = np.arange(len(y_source)) % config.source_stride == 0
    is_rest = y_source == 0
    keep &= (~is_rest) | (rng.random(len(y_source)) < config.rest_keep_fraction)
    index = np.flatnonzero(keep)
    weight = np.where(y_source[index] == 0, 1.0 / config.rest_keep_fraction, 1.0)
    return index, weight


def _assemble_training_set(
    X_source: np.ndarray,
    y_source: np.ndarray,
    X_calibration: np.ndarray | None,
    y_calibration: np.ndarray | None,
    config: ModelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (X_calibration is None) != (y_calibration is None):
        raise ValueError("X_calibration and y_calibration must both be given or both omitted.")
    if len(X_source) != len(y_source):
        raise ValueError("X_source and y_source must have the same length.")

    keep_index, weight = thin_source_indices(y_source, config)
    X = X_source[keep_index]
    y = y_source[keep_index]

    if X_calibration is not None and len(X_calibration) > 0:
        X = np.concatenate([X, X_calibration])
        y = np.concatenate([y, y_calibration])
        weight = np.concatenate([weight, np.full(len(y_calibration), config.calibration_weight)])
    return X, y, weight


def _new_booster(config: ModelConfig) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter = config.max_iter,
        learning_rate = config.learning_rate,
        max_leaf_nodes = config.max_leaf_nodes,
        early_stopping = False,
        random_state = config.seed,
    )


def _require_all_classes(y: np.ndarray, n_classes: int) -> None:
    missing = sorted(set(range(n_classes)) - set(np.unique(y).tolist()))
    if missing:
        raise ValueError(f"Source data has no windows for class(es) {missing}.")


class HierarchicalClassifier:
    """Stage 1: active vs rest. Stage 2: which gesture, trained on active windows only."""

    def __init__(self, n_classes: int, config: ModelConfig | None = None) -> None:
        if n_classes < 3:
            raise ValueError("Need rest plus at least two gestures (n_classes >= 3).")
        self.n_classes = n_classes
        self.config = config or ModelConfig()
        self._stage1: HistGradientBoostingClassifier | None = None
        self._stage2: HistGradientBoostingClassifier | None = None

    def fit(
        self,
        X_source: np.ndarray,
        y_source: np.ndarray,
        X_calibration: np.ndarray | None = None,
        y_calibration: np.ndarray | None = None,
    ) -> "HierarchicalClassifier":
        _require_all_classes(y_source, self.n_classes)
        X, y, weight = _assemble_training_set(X_source, y_source, X_calibration, y_calibration, self.config)
        self._stage1 = _new_booster(self.config).fit(X, (y > 0).astype(int), sample_weight = weight)
        active = y > 0
        self._stage2 = _new_booster(self.config).fit(X[active], y[active], sample_weight = weight[active])
        return self

    def predict_parts(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (P(active), gesture probabilities given active, shape (n, n_classes), column 0 = 0)."""
        if self._stage1 is None or self._stage2 is None:
            raise RuntimeError("fit() must be called before predicting.")
        p_active = self._stage1.predict_proba(X)[:, 1]
        gesture = np.zeros((len(X), self.n_classes))
        gesture[:, self._stage2.classes_] = self._stage2.predict_proba(X)
        return p_active, gesture

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_active, gesture = self.predict_parts(X)
        proba = gesture * p_active[:, None]
        proba[:, 0] = 1.0 - p_active
        return proba


class FlatClassifier:
    """One multi-class booster over rest and all gestures (the non-hierarchical comparison)."""

    def __init__(self, n_classes: int, config: ModelConfig | None = None) -> None:
        if n_classes < 3:
            raise ValueError("Need rest plus at least two gestures (n_classes >= 3).")
        self.n_classes = n_classes
        self.config = config or ModelConfig()
        self._model: HistGradientBoostingClassifier | None = None

    def fit(
        self,
        X_source: np.ndarray,
        y_source: np.ndarray,
        X_calibration: np.ndarray | None = None,
        y_calibration: np.ndarray | None = None,
    ) -> "FlatClassifier":
        _require_all_classes(y_source, self.n_classes)
        X, y, weight = _assemble_training_set(X_source, y_source, X_calibration, y_calibration, self.config)
        self._model = _new_booster(self.config).fit(X, y, sample_weight = weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("fit() must be called before predicting.")
        proba = np.zeros((len(X), self.n_classes))
        proba[:, self._model.classes_] = self._model.predict_proba(X)
        return proba
