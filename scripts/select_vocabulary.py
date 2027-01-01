"""
Choose the gesture vocabulary by greedy backward elimination, on development
subjects only.

Per development subject, an LDA is trained on repetitions `train_repetitions`
and scored on `selection_repetitions` (config.yaml, v2.vocabulary_selection).
The weakest gesture (lowest F1 in the pooled confusion matrix) is dropped, and
the process repeats from all 40 gestures down to a minimum size. Repetitions
2, 5 and 10 and the final test subjects are never read here.

This is vocabulary design, not a free lunch: it picks gestures that are easy to
tell apart, so downstream results describe THAT vocabulary.

Usage:
    python scripts/select_vocabulary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import yaml
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from src.v2_data import build_arrays
from src.vocabulary import greedy_backward_selection


def main() -> None:
    with open(REPO_ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)
    v2 = config["v2"]
    selection = v2["vocabulary_selection"]
    feature_dir = REPO_ROOT / "data" / "processed" / "features"
    encoding = json.loads((feature_dir / "label_encoding.json").read_text())
    all_gestures = [label for label, _ in sorted(encoding.items(), key = lambda item: item[1]) if label != "rest"]

    data = build_arrays(
        feature_dir = feature_dir,
        repetition_path = REPO_ROOT / "data" / "processed" / "full" / "windows_repetition.parquet",
        splits = ["train", "validation", "holdout"],
        vocabulary = all_gestures,
        subjects = v2["development_subjects"],
        include_rest = False,
    )
    print(f"{len(data.y):,} active windows, {len(np.unique(data.subject))} development subjects")

    train_mask = np.isin(data.repetition, selection["train_repetitions"])
    score_mask = np.isin(data.repetition, selection["selection_repetitions"])

    def confusion_for(classes: list[int]) -> np.ndarray:
        index = {c: i for i, c in enumerate(classes)}
        confusion = np.zeros((len(classes), len(classes)))
        in_set = np.isin(data.y, classes)
        for subject in np.unique(data.subject):
            mine = in_set & (data.subject == subject)
            train, score = mine & train_mask, mine & score_mask
            scaler = StandardScaler().fit(data.X[train])
            model = LinearDiscriminantAnalysis().fit(scaler.transform(data.X[train]), data.y[train])
            predicted = model.predict(scaler.transform(data.X[score]))
            for true_label, predicted_label in zip(data.y[score], predicted):
                confusion[index[true_label], index[predicted_label]] += 1
        return confusion

    path = greedy_backward_selection(list(range(1, len(all_gestures) + 1)), confusion_for, min_classes = 6)
    report = []
    for record in path:
        names = [all_gestures[c - 1] for c in record["classes"]]
        report.append({**record, "gestures": names})
        print(f"{record['n_classes']:2d} gestures: accuracy {record['accuracy']:.3f}  macro-F1 {record['macro_f1']:.3f}")

    chosen = next(r for r in report if r["n_classes"] == selection["n_gestures"])
    out_path = REPO_ROOT / "reports" / "v2_vocabulary_path.json"
    out_path.write_text(json.dumps(report, indent = 2))
    print(f"\nChosen vocabulary ({selection['n_gestures']} gestures): {chosen['gestures']}")
    print(f"Wrote the full path to {out_path}")
    print("Paste into config.yaml under v2.vocabulary:")
    print("  vocabulary: " + json.dumps(chosen["gestures"]))


if __name__ == "__main__":
    main()
