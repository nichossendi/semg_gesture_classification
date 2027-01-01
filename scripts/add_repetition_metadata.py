"""
Add per-window repetition numbers (needed for the v2 calibration protocol).

v1 windowing did not carry `rerepetition` forward. This rebuilds it from the raw
csv using each window's `frame_row_start` / `frame_row_end`, which index into the
exercise-filtered, subject-filtered frame exactly as scripts/run_windowing.py
built it, and fails loudly if the two do not line up.

Usage:
    python scripts/add_repetition_metadata.py

Reads only four csv columns (the full csv is ~3.3GB with 38 columns), so it also
runs on a machine with little memory. Writes
data/processed/full/windows_repetition.parquet with columns
window_index, rerepetition (raw; 0 = rest) and repetition (rest windows assigned
to a neighbouring repetition, see src.repetitions.assign_rest_repetitions).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import yaml

from src.repetitions import assign_rest_repetitions, repetition_at_window

EXERCISES = (2, 3)  # same selection as run_windowing.py


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--csv", type = Path, default = REPO_ROOT / "data" / "raw" / "Ninapro_DB1.csv")
    parser.add_argument("--windows-dir", type = Path, default = REPO_ROOT / "data" / "processed" / "full")
    args = parser.parse_args()

    with open(REPO_ROOT / "config.yaml") as f:
        subject_ids = yaml.safe_load(f)["subject_split"]["subject_ids"]

    frame = pd.read_csv(args.csv, usecols = ["exercise", "restimulus", "rerepetition", "subject"], dtype = "int16")
    frame = frame[frame["exercise"].isin(EXERCISES)]
    frame = frame[frame["subject"].isin(subject_ids)].reset_index(drop = True)
    metadata = pd.read_parquet(args.windows_dir / "windows_metadata.parquet")

    start = metadata["frame_row_start"].to_numpy()
    end = metadata["frame_row_end"].to_numpy()
    for column in ("subject", "exercise", "restimulus"):
        if not np.array_equal(frame[column].to_numpy()[start], metadata[column].to_numpy()):
            raise ValueError(
                f"{column} at frame_row_start does not match windows_metadata.parquet. "
                "The csv/frame used here is not the one the windows were built from."
            )

    raw = repetition_at_window(frame["rerepetition"].to_numpy(), start, end)
    assigned = assign_rest_repetitions(metadata["subject"].to_numpy(), metadata["exercise"].to_numpy(), raw)
    if not np.array_equal(assigned[raw > 0], raw[raw > 0]):
        raise ValueError("Active windows changed repetition during rest assignment.")

    out = pd.DataFrame(
        {
            "window_index": metadata["window_index"].to_numpy(),
            "rerepetition": raw,
            "repetition": assigned,
        }
    )
    out_path = args.windows_dir / "windows_repetition.parquet"
    out.to_parquet(out_path, index = False)

    print(f"Wrote {len(out):,} rows to {out_path}")
    print("Active windows per repetition:")
    print(out[out["rerepetition"] > 0].groupby("rerepetition").size().to_string())
    per_subject = out[out["rerepetition"] > 0].groupby(metadata["subject"])["rerepetition"].nunique()
    print(f"Repetitions per subject: min {per_subject.min()}, max {per_subject.max()} (expect 10 for all {len(per_subject)})")


if __name__ == "__main__":
    main()
