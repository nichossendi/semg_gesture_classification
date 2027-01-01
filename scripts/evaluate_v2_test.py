"""
Final v2 evaluation on the three reserved test subjects (config v2.final_test_subjects).

Run it once, after every v2 decision is frozen (V2_PROTOCOL.md). These subjects
were never evaluated in v1 and are never read by any other script (src.v2_data
refuses the 'test' split unless allow_test is set, and only this script sets it).

Source model: all development subjects. For each test subject, calibrated models
use the first k calibration repetitions (k = v2.calibration_repetitions is the
pre-registered primary claim; the other k values complete the calibration-budget
curve and were not used to choose anything). Scored on repetitions 2, 5 and 10 only.

The script refuses to overwrite an existing result file unless --force is given,
and every result records how many times it has been run.

Usage:
    python scripts/evaluate_v2_test.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import yaml

from src.calibration import CalibrationProtocol
from src.hierarchical import HierarchicalClassifier, ModelConfig
from src.metrics_v2 import end_to_end_metrics, gesture_metrics
from src.smoothing import causal_moving_average
from src.v2_data import build_arrays

REPORTED_KS = (0, 1, 3, 5, 7)
OUT_PATH = REPO_ROOT / "reports" / "v2_test_results.json"


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--force", action = "store_true", help = "Run again and keep a record that this is a repeat.")
    args = parser.parse_args()

    previous_runs = 0
    if OUT_PATH.exists():
        if not args.force:
            raise SystemExit(f"{OUT_PATH} already exists. The test subjects are evaluated once; pass --force to repeat (it is logged).")
        previous_runs = json.loads(OUT_PATH.read_text()).get("run_number", 1)

    with open(REPO_ROOT / "config.yaml") as f:
        v2 = yaml.safe_load(f)["v2"]
    vocabulary = v2["vocabulary"]
    model_config = ModelConfig.from_config(v2["model"])
    window = v2["model"]["smoothing_window"]
    protocol = CalibrationProtocol.from_config(v2)
    primary_k = v2["calibration_repetitions"]
    n_classes = len(vocabulary) + 1
    feature_dir = REPO_ROOT / "data" / "processed" / "features"
    repetition_path = REPO_ROOT / "data" / "processed" / "full" / "windows_repetition.parquet"

    source = build_arrays(
        feature_dir = feature_dir, repetition_path = repetition_path,
        splits = ["train", "validation", "holdout"], vocabulary = vocabulary,
        subjects = v2["development_subjects"],
    )
    target = build_arrays(
        feature_dir = feature_dir, repetition_path = repetition_path,
        splits = ["test"], vocabulary = vocabulary,
        subjects = v2["final_test_subjects"], allow_test = True,
    )
    if set(np.unique(source.subject)) & set(np.unique(target.subject)):
        raise ValueError("Development and test subjects overlap.")

    base = HierarchicalClassifier(n_classes, model_config).fit(source.X, source.y)
    results: dict[str, dict[int, dict[str, float]]] = {}
    for subject in v2["final_test_subjects"]:
        mine = np.flatnonzero(target.subject == subject)
        for k in sorted(set(REPORTED_KS) | {primary_k}):
            calibration, evaluation = protocol.masks(target.repetition[mine], k)
            cal, ev = mine[calibration], mine[evaluation]
            model = base if k == 0 else HierarchicalClassifier(n_classes, model_config).fit(
                source.X, source.y, target.X[cal], target.y[cal]
            )
            p_active, gesture = model.predict_parts(target.X[ev])
            proba = gesture * p_active[:, None]
            proba[:, 0] = 1.0 - p_active
            groups = np.concatenate([[0], np.cumsum(np.diff(target.window_index[ev]) != 1)])
            smoothed_proba = causal_moving_average(proba, groups, window)
            smoothed_gesture = causal_moving_average(gesture, groups, window)
            record = end_to_end_metrics(target.y[ev], smoothed_proba.argmax(axis = 1), n_classes)
            record.update(gesture_metrics(target.y[ev], smoothed_gesture))
            record["n_eval_windows"] = int(len(ev))
            results.setdefault(f"k{k}", {})[int(subject)] = record

    metrics = ["macro_f1", "balanced_accuracy", "accuracy", "gesture_accuracy", "gesture_macro_f1"]
    summary = {
        key: {m: float(np.mean([r[m] for r in per_subject.values()])) for m in metrics}
        for key, per_subject in results.items()
    }
    out = {
        "run_number": previous_runs + 1,
        "primary": f"k{primary_k}",
        "vocabulary": vocabulary,
        "final_test_subjects": v2["final_test_subjects"],
        "smoothing_window": window,
        "summary_mean_over_subjects": summary,
        "per_subject": results,
    }
    OUT_PATH.write_text(json.dumps(out, indent = 2))
    print(f"Run number {out['run_number']}. Mean over {len(v2['final_test_subjects'])} test subjects:")
    for key in sorted(summary):
        tag = "  <- primary claim" if key == out["primary"] else ""
        print(f"{key:4s}" + "".join(f"  {m}={summary[key][m]:.3f}" for m in metrics) + tag)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
