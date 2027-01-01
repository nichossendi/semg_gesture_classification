"""
The v2 experiment ladder on the DEVELOPMENT subjects only.

Each rung adds one idea to the one before it, so the report shows what each
idea is worth. Subject-grouped k-fold over the development pool: the people
being scored never contribute source windows. For calibrated rungs the scored
person also contributes `k` repetitions of every gesture (never repetitions
2, 5 or 10, which are what is scored).

Rungs
    flat_zero_shot            one multi-class model, new person, no calibration, no smoothing
    hier_zero_shot            + hierarchy (rest vs active, then gesture)
    hier_zero_shot_smoothed   + causal smoothing over the last `smoothing_window` windows
    hier_calibrated_k{k}      + k calibration repetitions per gesture from the new person

The final test subjects are never loaded here (src.v2_data refuses 'test').

Usage (each fold is cached, so an interrupted run resumes):
    python scripts/run_v2_ladder.py              # all folds, then the summary
    python scripts/run_v2_ladder.py --fold 0     # one fold only
    python scripts/run_v2_ladder.py --collect    # summary from the cached folds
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

import numpy as np
import yaml
from sklearn.model_selection import GroupKFold

from src.calibration import CalibrationProtocol
from src.hierarchical import FlatClassifier, HierarchicalClassifier, ModelConfig
from src.metrics_v2 import end_to_end_metrics, gesture_metrics
from src.smoothing import causal_moving_average
from src.v2_data import build_arrays

CALIBRATION_KS = (1, 3, 5, 7)


def contiguous_groups(window_index: np.ndarray) -> np.ndarray:
    """Group id that changes wherever consecutive windows are not consecutive in time."""
    return np.concatenate([[0], np.cumsum(np.diff(window_index) != 1)])


def score_person(y, gesture, proba, groups, window, n_classes):
    """End-to-end and gesture metrics for one person's evaluation windows, with optional smoothing."""
    smoothed_proba = causal_moving_average(proba, groups, window)
    smoothed_gesture = causal_moving_average(gesture, groups, window)
    result = end_to_end_metrics(y, smoothed_proba.argmax(axis = 1), n_classes)
    result.update(gesture_metrics(y, smoothed_gesture))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--fold", type = int, default = None)
    parser.add_argument("--collect", action = "store_true")
    args = parser.parse_args()
    with open(REPO_ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)
    v2 = config["v2"]
    vocabulary = v2["vocabulary"]
    if not vocabulary:
        raise SystemExit("config.yaml v2.vocabulary is empty; run scripts/select_vocabulary.py first.")
    model_config = ModelConfig.from_config(v2["model"])
    window = v2["model"]["smoothing_window"]
    protocol = CalibrationProtocol.from_config(v2)
    n_classes = len(vocabulary) + 1

    data = build_arrays(
        feature_dir = REPO_ROOT / "data" / "processed" / "features",
        repetition_path = REPO_ROOT / "data" / "processed" / "full" / "windows_repetition.parquet",
        splits = ["train", "validation", "holdout"],
        vocabulary = vocabulary,
        subjects = v2["development_subjects"],
    )
    print(
        f"{len(data.y):,} windows, {len(np.unique(data.subject))} development subjects, "
        f"{n_classes} classes ({100 * np.mean(data.y == 0):.1f}% rest)"
    )

    cache_dir = REPO_ROOT / "reports" / "v2_ladder_folds"
    cache_dir.mkdir(exist_ok = True)
    started = time.time()
    folds = list(GroupKFold(n_splits = v2["cv_folds"]).split(data.X, data.y, groups = data.subject))
    wanted = [args.fold] if args.fold is not None else range(len(folds))
    for fold in ([] if args.collect else wanted):
        cache_path = cache_dir / f"fold{fold}.json"
        if cache_path.exists():
            print(f"fold {fold} already cached, skipping")
            continue
        results: dict[str, dict[int, dict[str, float]]] = {}
        source, target = folds[fold]
        flat = FlatClassifier(n_classes, model_config).fit(data.X[source], data.y[source])
        hier = HierarchicalClassifier(n_classes, model_config).fit(data.X[source], data.y[source])
        for subject in np.unique(data.subject[target]):
            mine = np.flatnonzero(data.subject == subject)
            _, evaluation = protocol.masks(data.repetition[mine], 0)
            ev = mine[evaluation]
            y, X, groups = data.y[ev], data.X[ev], contiguous_groups(data.window_index[ev])

            proba = flat.predict_proba(X)
            results.setdefault("flat_zero_shot", {})[int(subject)] = score_person(y, proba, proba, groups, 1, n_classes)

            p_active, gesture = hier.predict_parts(X)
            proba = gesture * p_active[:, None]
            proba[:, 0] = 1.0 - p_active
            results.setdefault("hier_zero_shot", {})[int(subject)] = score_person(y, gesture, proba, groups, 1, n_classes)
            results.setdefault("hier_zero_shot_smoothed", {})[int(subject)] = score_person(y, gesture, proba, groups, window, n_classes)

            for k in CALIBRATION_KS:
                calibration, _ = protocol.masks(data.repetition[mine], k)
                cal = mine[calibration]
                model = HierarchicalClassifier(n_classes, model_config).fit(
                    data.X[source], data.y[source], data.X[cal], data.y[cal]
                )
                p_active, gesture = model.predict_parts(X)
                proba = gesture * p_active[:, None]
                proba[:, 0] = 1.0 - p_active
                results.setdefault(f"hier_calibrated_k{k}", {})[int(subject)] = score_person(
                    y, gesture, proba, groups, window, n_classes
                )
        cache_path.write_text(json.dumps(results))
        print(f"fold {fold + 1}/{v2['cv_folds']} done ({time.time() - started:.0f}s)", flush = True)

    cached = sorted(cache_dir.glob("fold*.json"))
    if len(cached) < len(folds):
        print(f"{len(cached)}/{len(folds)} folds cached; run the remaining folds, then --collect.")
        return
    results = {}
    for path in cached:
        for rung, per_subject in json.loads(path.read_text()).items():
            results.setdefault(rung, {}).update({int(k): v for k, v in per_subject.items()})

    metrics = ["macro_f1", "balanced_accuracy", "accuracy", "gesture_accuracy", "gesture_macro_f1"]
    summary = {}
    print(f"\n{'rung':28s}" + "".join(f"{m:>20s}" for m in metrics))
    for rung, per_subject in results.items():
        summary[rung] = {
            m: {
                "mean": float(np.mean([r[m] for r in per_subject.values()])),
                "std": float(np.std([r[m] for r in per_subject.values()])),
            }
            for m in metrics
        }
        print(f"{rung:28s}" + "".join(f"{summary[rung][m]['mean']:20.3f}" for m in metrics))

    out = {
        "protocol": {
            "vocabulary": vocabulary,
            "evaluation_repetitions": list(protocol.evaluation_repetitions),
            "calibration_order": list(protocol.calibration_order),
            "smoothing_window": window,
            "cv_folds": v2["cv_folds"],
            "n_subjects": len(np.unique(data.subject)),
            "model": v2["model"],
        },
        "summary": summary,
        "per_subject": results,
    }
    out_path = REPO_ROOT / "reports" / "v2_ladder_results.json"
    out_path.write_text(json.dumps(out, indent = 2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
