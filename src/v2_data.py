"""
Feature arrays for the v2 protocol, restricted to a gesture vocabulary and
joined with per-window repetition numbers.

Reuses v1's saved feature matrices (data/processed/features/*.npz) and label
encoding. ZC columns are dropped exactly as in v1 (the signal is rectified).
The test split is refused unless explicitly allowed, so only the one final
evaluation script can ever read it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import select_feature_columns


@dataclass
class V2Arrays:
    X: np.ndarray               # (n, n_features) float32
    y: np.ndarray               # (n,) 0 = rest, 1..G = vocabulary order
    subject: np.ndarray
    repetition: np.ndarray      # 1..10; rest windows carry their neighbouring repetition
    window_index: np.ndarray
    class_names: list[str]      # ["rest", *vocabulary]


def build_arrays(
    *,
    feature_dir: str | Path,
    repetition_path: str | Path,
    splits: list[str],
    vocabulary: list[str],
    subjects: list[int] | None = None,
    include_rest: bool = True,
    allow_test: bool = False,
) -> V2Arrays:
    if "test" in splits and not allow_test:
        raise ValueError("The test split may only be read by the final evaluation script (allow_test = True).")
    feature_dir = Path(feature_dir)
    encoding = json.loads((feature_dir / "label_encoding.json").read_text())
    columns = json.loads((feature_dir / "feature_columns.json").read_text())
    unknown = [label for label in vocabulary if label not in encoding]
    if unknown:
        raise ValueError(f"Vocabulary label(s) not in the label encoding: {unknown}")
    mask, _ = select_feature_columns(columns)

    parts = []
    for split in splits:
        data = np.load(feature_dir / f"{split}.npz")
        parts.append((data["X"][:, mask].astype(np.float32), data["y"], data["subject"], data["window_index"]))
    X = np.concatenate([p[0] for p in parts])
    y_code = np.concatenate([p[1] for p in parts])
    subject = np.concatenate([p[2] for p in parts])
    window_index = np.concatenate([p[3] for p in parts])

    if subjects is not None:
        missing = sorted(set(subjects) - set(np.unique(subject).tolist()))
        if missing:
            raise ValueError(f"Requested subject(s) {missing} are not in splits {splits}.")
        keep = np.isin(subject, subjects)
        X, y_code, subject, window_index = X[keep], y_code[keep], subject[keep], window_index[keep]

    local = {encoding["rest"]: 0} if include_rest else {}
    local.update({encoding[label]: index + 1 for index, label in enumerate(vocabulary)})
    keep = np.isin(y_code, list(local))
    X, y_code, subject, window_index = X[keep], y_code[keep], subject[keep], window_index[keep]
    y = np.array([local[c] for c in y_code], dtype = np.int64)

    repetition_table = pd.read_parquet(repetition_path).set_index("window_index")["repetition"]
    repetition = repetition_table.reindex(window_index).to_numpy()
    if np.isnan(repetition.astype(float)).any():
        raise ValueError("Some windows have no repetition number; rebuild windows_repetition.parquet.")

    order = np.lexsort((window_index, subject))
    return V2Arrays(
        X = X[order],
        y = y[order],
        subject = subject[order],
        repetition = repetition[order].astype(np.int16),
        window_index = window_index[order],
        class_names = ["rest", *vocabulary],
    )
