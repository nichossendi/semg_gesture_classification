"""Causal temporal smoothing of per-window predictions."""

from __future__ import annotations

import numpy as np


def causal_moving_average(values: np.ndarray, groups: np.ndarray, window: int) -> np.ndarray:
    """
    Average each row with the previous `window - 1` rows of the same group.

    Causal: row t uses only rows t - window + 1 .. t, never a later one, so it
    can run in a real-time controller. The cost is delay: a gesture change has
    to win a share of the window before it flips the decision.

    `values` is (n,) or (n, n_columns), in time order within each group, and each
    group must occupy one contiguous block of rows (a group id that reappears
    after another group would silently be smoothed as two separate blocks).
    Rows of one group never see rows of another.

    Raises
    ------
    ValueError
        If window < 1, lengths differ, or a group is not contiguous.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}.")
    array = np.asarray(values, dtype = np.float64)
    group_ids = np.asarray(groups)
    if len(array) != len(group_ids):
        raise ValueError(f"values ({len(array)}) and groups ({len(group_ids)}) must have the same length.")
    if window == 1 or len(array) == 0:
        return array.copy()

    two_d = array.reshape(len(array), -1)
    boundaries = np.flatnonzero(group_ids[1:] != group_ids[:-1]) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(array)]])
    block_groups = group_ids[starts]
    if len(set(block_groups.tolist())) != len(block_groups):
        raise ValueError("Each group must occupy one contiguous block of rows.")

    out = np.empty_like(two_d)
    for start, end in zip(starts, ends):
        block = two_d[start:end]
        cumulative = np.concatenate([np.zeros((1, block.shape[1])), np.cumsum(block, axis = 0)])
        position = np.arange(len(block))
        low = np.maximum(position - window + 1, 0)
        out[start:end] = (cumulative[position + 1] - cumulative[low]) / (position + 1 - low)[:, None]
    return out.reshape(array.shape)
