"""
One development fold of the CNN ladder, written so it can be tested without
PyTorch: the classifier and the window loader are passed in.

For each person in the held-out fold:
  * cnn_zero_shot        pre-trained on the other folds' people only
  * cnn_calibrated_k{k}  that network fine-tuned on the person's first k
                         calibration repetitions
Everything is scored on repetitions 2, 5, 10 only, after the same causal
smoothing as the boosting rungs.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.calibration import CalibrationProtocol
from src.hierarchical import ModelConfig, thin_source_indices
from src.scoring_v2 import contiguous_groups, score_proba
from src.v2_data import V2Arrays


def run_fold(
    *,
    data: V2Arrays,
    source: np.ndarray,
    target: np.ndarray,
    protocol: CalibrationProtocol,
    ks: tuple[int, ...],
    model_config: ModelConfig,
    smoothing_window: int,
    n_classes: int,
    make_classifier: Callable[[], object],
    load_windows: Callable[[np.ndarray], np.ndarray],
    only_first_subject: bool = False,
) -> dict[str, dict[int, dict[str, float]]]:
    if set(np.unique(data.subject[source])) & set(np.unique(data.subject[target])):
        raise ValueError("Source and target people overlap.")

    keep, weight = thin_source_indices(data.y[source], model_config)
    rows = source[keep]
    base = make_classifier().fit(load_windows(data.window_index[rows]), data.y[rows], weight)

    results: dict[str, dict[int, dict[str, float]]] = {}
    subjects = np.unique(data.subject[target])
    for subject in subjects[:1] if only_first_subject else subjects:
        mine = np.flatnonzero(data.subject == subject)
        _, evaluation = protocol.masks(data.repetition[mine], 0)
        ev = mine[evaluation]
        y = data.y[ev]
        W_ev = load_windows(data.window_index[ev])
        groups = contiguous_groups(data.window_index[ev])

        results.setdefault("cnn_zero_shot", {})[int(subject)] = score_proba(
            y, base.predict_proba(W_ev), groups, smoothing_window, n_classes
        )
        for k in ks:
            calibration, evaluation_k = protocol.masks(data.repetition[mine], k)
            if not np.array_equal(mine[evaluation_k], ev):
                raise AssertionError("Evaluation windows changed with k.")
            cal = mine[calibration]
            if set(cal.tolist()) & set(ev.tolist()):
                raise AssertionError("A calibration window is also an evaluation window.")
            model = base.adapt(load_windows(data.window_index[cal]), data.y[cal])
            results.setdefault(f"cnn_calibrated_k{k}", {})[int(subject)] = score_proba(
                y, model.predict_proba(W_ev), groups, smoothing_window, n_classes
            )
    return results
