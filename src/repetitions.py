"""
Per-window repetition numbers, needed for calibration/evaluation splits.

Ninapro DB1 has each gesture performed 10 times (`rerepetition` 1..10 in the
csv; 0 marks rest). v1 windowing did not carry this column forward, so it is
rebuilt here from the raw rows each window came from. A calibration protocol
that splits by repetition is only leak-free if every window of one repetition
lands on the same side, which is why windows are never split mid-run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def repetition_at_window(
    rerepetition_by_row: np.ndarray,
    frame_row_start: np.ndarray,
    frame_row_end: np.ndarray,
) -> np.ndarray:
    """
    Look up each window's rerepetition from the row-level column.

    Raises
    ------
    ValueError
        If a window's first and last rows disagree. A window never crosses a
        run boundary and rerepetition is part of the run key, so disagreement
        means the row positions do not belong to this frame.
    """
    values = np.asarray(rerepetition_by_row)
    start = np.asarray(frame_row_start)
    end = np.asarray(frame_row_end)
    at_start = values[start]
    at_end = values[end]
    if np.any(at_start != at_end):
        raise ValueError(
            f"{int(np.sum(at_start != at_end))} window(s) have different rerepetition values at "
            "their first and last rows. frame_row_start/end do not match this frame."
        )
    return at_start.astype(np.int16)


def assign_rest_repetitions(
    subject: np.ndarray,
    exercise: np.ndarray,
    rerepetition: np.ndarray,
) -> np.ndarray:
    """
    Give rest windows a repetition number so they can be split like active ones.

    `rerepetition == 0` marks rest. Each rest window takes the number of the
    most recent active run in the same (subject, exercise); rest that precedes
    the first active run takes the number of the first one that follows. Whole
    rest runs therefore move together, and no window of one repetition's rest
    is shared across a calibration/evaluation boundary.

    All three arrays must be in recording order within each (subject, exercise),
    which is the row order windows_metadata.parquet is already saved in.

    Raises
    ------
    ValueError
        If lengths differ, or a (subject, exercise) group has no active run.
    """
    if not (len(subject) == len(exercise) == len(rerepetition)):
        raise ValueError("subject, exercise and rerepetition must have the same length.")

    frame = pd.DataFrame(
        {
            "subject": np.asarray(subject),
            "exercise": np.asarray(exercise),
            "repetition": np.asarray(rerepetition, dtype = float),
        }
    )
    frame.loc[frame["repetition"] == 0, "repetition"] = np.nan
    filled = frame.groupby(["subject", "exercise"])["repetition"].transform(lambda v: v.ffill().bfill())
    if filled.isna().any():
        raise ValueError("At least one (subject, exercise) group has no active run to borrow a repetition from.")
    return filled.to_numpy().astype(np.int16)
