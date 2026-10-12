"""
Join windowed data to the existing subject split and prepare CNN inputs.

Usage:
    python scripts/prepare_cnn_splits.py --windows-dir data/processed/full --out data/processed/cnn

Unlike scripts/build_features.py, this script does NOT copy the EMG array
per split. windows_emg.npy is ~1.5GB (1.89M x 20 x 10 float64)
and duplicating it four times over for train/validation/test/holdout
would cost real disk space for no benefit, since the CNN's dataset reads
directly from the single shared array via memory-mapped, index-based
access (src/cnn_dataset.py). This script saves only, per split: the
window_index positions into that array and the integer-encoded labels,
small arrays that fully describe "which rows, which label" without
touching the EMG data itself.

Reuses the exact same subject_split from config.yaml and the same
validate_subject_split check as every other split-consuming script in
this project (build_features.py, train_lda_baseline.py, ...). The split
was derived once and is never re-derived. Also reuses src.labels.build_label_encoding,
so the CNN's class indices are identical to the classical baselines'.
Label 7 means the same gesture everywhere in this project,
not just within one script.

Also computes per-channel normalization statistics (mean, std) from the
TRAIN split only, in chunks, so this script never needs windows_emg.npy
fully loaded into RAM, the same train-only-fit discipline as
StandardScaler in every classical baseline, applied here to a
raw-signal CNN instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import numpy as np
import yaml

from src.cnn_dataset import compute_channel_stats  # noqa: E402
from src.labels import build_label_encoding, save_label_encoding  # noqa: E402
from src.split import SPLIT_NAMES, validate_subject_split  # noqa: E402

def load_config() -> dict:
    with open(REPO_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)

def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--windows-dir", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument("--stats-chunk-size", type = int, default = 50_000)
    args = parser.parse_args()

    config = load_config()
    subject_split = config["subject_split"]

    windows_dir = REPO_ROOT / args.windows_dir
    print(f"Loading window metadata from {windows_dir}")
    t0 = time.time()
    metadata = pd.read_parquet(windows_dir / "windows_metadata.parquet")
    print(f"Loaded {len(metadata):,} window rows in {time.time() - t0:.1f}s")

    emg_path = windows_dir / "windows_emg.npy"
    emg_shape = np.load(emg_path, mmap_mode = "r").shape
    if emg_shape[0] != len(metadata):
        raise ValueError(
            f"windows_emg.npy has {emg_shape[0]:,} rows but metadata has "
            f"{len(metadata):,}. These are supposed to be row-aligned "
            "(see scripts/run_windowing.py's save_windows)."
        )
    print(f"windows_emg.npy shape: {emg_shape}  (n_windows, window_samples, n_channels)")

    print("\nBuilding label encoding (shared with the classical baselines)...")
    label_encoding = build_label_encoding(set(metadata["composite_label"].unique()))
    print(f"{len(label_encoding)} classes")
    metadata = metadata.copy()
    metadata["label_id"] = metadata["composite_label"].map(label_encoding)
    if metadata["label_id"].isna().any():
        raise ValueError(
            "Some composite_label values did not map to the label encoding,"
            "investigate before trusting this split."
        )

    all_subjects = subject_split["subject_ids"]
    split_groups = {name: subject_split[name] for name in SPLIT_NAMES}
    validate_subject_split(split_groups, expected_subject_ids = all_subjects)

    args.out.mkdir(parents = True, exist_ok = True)
    save_label_encoding(label_encoding, REPO_ROOT / args.out / "label_encoding.json")

    print("\nSplitting (index + label arrays only, windows_emg.npy itself is not copied):")
    split_sizes: dict[str, int] = {}
    train_indices: np.ndarray | None = None
    for split_name in SPLIT_NAMES:
        subjects_in_split = set(subject_split[split_name])
        mask = metadata["subject"].isin(subjects_in_split).to_numpy()
        if not mask.any():
            raise ValueError(f"Split '{split_name}' matched zero windows, check config.yaml's subject lists.")

        window_index = metadata.loc[mask, "window_index"].to_numpy()
        label_id = metadata.loc[mask, "label_id"].to_numpy().astype(np.int64)
        subject = metadata.loc[mask, "subject"].to_numpy()

        split_path = REPO_ROOT / args.out / f"{split_name}_indices.npz"
        np.savez(split_path, window_index = window_index, label_id = label_id, subject = subject)
        split_sizes[split_name] = int(mask.sum())
        print(f"  {split_name:<10} {mask.sum():>9,} windows  -> {split_path}")

        if split_name == "train":
            train_indices = window_index

    assert train_indices is not None  # SPLIT_NAMES always includes "train"

    print("\nComputing per-channel normalization stats from TRAIN windows only...")
    t0 = time.time()
    channel_mean, channel_std = compute_channel_stats(emg_path, train_indices, chunk_size = args.stats_chunk_size)
    print(f"Computed in {time.time() - t0:.1f}s")
    print(f"  channel_mean: {np.round(channel_mean, 5).tolist()}")
    print(f"  channel_std:  {np.round(channel_std, 5).tolist()}")

    stats = {
        "channel_mean": channel_mean.tolist(),
        "channel_std": channel_std.tolist(),
        "n_channels": int(emg_shape[2]),
        "window_samples": int(emg_shape[1]),
        "computed_from_split": "train",
        "n_windows_used": int(len(train_indices)),
    }
    with open(REPO_ROOT / args.out / "normalization_stats.json", "w") as f:
        json.dump(stats, f, indent = 2)
    print("Saved normalization_stats.json")

    manifest = {
        "emg_path": str(emg_path),
        "windows_metadata_path": str(windows_dir / "windows_metadata.parquet"),
        "split_sizes": split_sizes,
        "n_classes": len(label_encoding),
        "n_channels": int(emg_shape[2]),
        "window_samples": int(emg_shape[1]),
    }
    with open(REPO_ROOT / args.out / "cnn_split_manifest.json", "w") as f:
        json.dump(manifest, f, indent = 2)
    print(f"\nSaved cnn_split_manifest.json: {manifest}")

if __name__ == "__main__":
    main()