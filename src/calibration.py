"""
Per-user calibration protocol, defined by repetition.

A new user performs each gesture `k` times (calibration repetitions). Models
are adapted on those windows and scored on repetitions the user performed that
were never used for calibration or for choosing the gesture vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen = True)
class CalibrationProtocol:
    evaluation_repetitions: tuple[int, ...]
    calibration_order: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(set(self.evaluation_repetitions)) != len(self.evaluation_repetitions):
            raise ValueError("evaluation_repetitions contains duplicates.")
        if len(set(self.calibration_order)) != len(self.calibration_order):
            raise ValueError("calibration_order contains duplicates.")
        overlap = set(self.evaluation_repetitions) & set(self.calibration_order)
        if overlap:
            raise ValueError(f"Repetitions {sorted(overlap)} are both calibration and evaluation repetitions.")

    @classmethod
    def from_config(cls, v2_config: dict) -> "CalibrationProtocol":
        return cls(
            evaluation_repetitions = tuple(v2_config["evaluation_repetitions"]),
            calibration_order = tuple(v2_config["calibration_repetition_order"]),
        )

    def calibration_repetitions(self, k: int) -> tuple[int, ...]:
        """The first `k` repetitions in the fixed calibration order (k = 0 means no calibration)."""
        if not 0 <= k <= len(self.calibration_order):
            raise ValueError(f"k must be between 0 and {len(self.calibration_order)}, got {k}.")
        return self.calibration_order[:k]

    def masks(self, repetition: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Boolean (calibration, evaluation) masks over one person's windows."""
        calibration = np.isin(repetition, self.calibration_repetitions(k))
        evaluation = np.isin(repetition, self.evaluation_repetitions)
        if np.any(calibration & evaluation):
            raise ValueError("A window is both a calibration and an evaluation window.")
        return calibration, evaluation
