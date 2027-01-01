"""
Final evaluation of the v2 CNN rung on the three reserved test subjects.

READ THIS BEFORE RUNNING. The test subjects (11, 14, 19) were already scored once
by the boosting rung (reports/v2_test_results.json, run 1). The CNN idea was
prompted by that result, so this is a SECOND look at the same people. To keep it
honest the script refuses to run unless all of these hold:

  1. The CNN setting passed with --tag was chosen on development subjects only:
     it must have the highest development macro-F1 at the primary k among all
     reports/v2_cnn_ladder_*.json files (the pre-registered search has four).
  2. It beat the boosting rung on development by at least the pre-registered
     margin (config v2.cnn.test_rule): CNN dev macro-F1 at k >= boosting dev
     macro-F1 at k + margin.
  3. The result file does not exist yet (or --force is given, which is logged).

If (2) fails, the right report is "the CNN did not beat boosting on development
data" and the test subjects stay untouched by this rung. --override skips checks
1 and 2, and the output records that it was used.

Usage:
    python scripts/evaluate_v2_cnn_test.py --tag all_lr0.0001
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# PyTorch must be imported before scikit-learn: with scikit-learn loaded first, CNN training
# segfaults in batch-norm on macOS/conda (scripts/diagnose_torch.py). OMP_NUM_THREADS=1 also avoids it.
import torch  # noqa: F401
import numpy as np
import yaml

from src.calibration import CalibrationProtocol
from src.cnn_v2 import CNNClassifier, CNNConfig, load_windows, thinned_source
from src.hierarchical import ModelConfig
from src.scoring_v2 import contiguous_groups, score_proba
from src.v2_data import build_arrays

REPORTED_KS = (0, 1, 3, 5, 7)
OUT_PATH = REPO_ROOT / "reports" / "v2_cnn_test_results.json"
METRICS = ["macro_f1", "balanced_accuracy", "accuracy", "gesture_accuracy", "gesture_macro_f1"]


def check_pre_registered_rule(tag: str, v2: dict) -> dict:
    """Return the evidence for the two development-only conditions, or exit."""
    rule = v2["cnn"]["test_rule"]
    k = rule["k"]
    metric = rule["metric"]
    margin = rule["margin"]
    candidates = {}
    for path in sorted((REPO_ROOT / "reports").glob("v2_cnn_ladder_*.json")):
        found = json.loads(path.read_text())
        candidates[found["tag"]] = found["summary"][f"cnn_calibrated_k{k}"][metric]["mean"]
    if tag not in candidates:
        raise SystemExit(f"No development result for tag {tag!r}. Run scripts/run_v2_cnn_ladder.py and --collect first.")
    best_tag = max(candidates, key = candidates.get)
    if best_tag != tag:
        raise SystemExit(
            f"Tag {tag!r} is not the best development setting at k = {k} ({metric}): {candidates}. "
            f"Use --tag {best_tag}."
        )
    boosting = json.loads((REPO_ROOT / "reports" / "v2_ladder_results.json").read_text())
    boosting_value = boosting["summary"][f"hier_calibrated_k{k}"][metric]["mean"]
    if candidates[tag] < boosting_value + margin:
        raise SystemExit(
            f"Pre-registered rule not met: CNN development {metric} at k = {k} is {candidates[tag]:.3f}; "
            f"boosting is {boosting_value:.3f} and the required margin is {margin}. "
            "Report this as a development-only negative result; the test subjects stay unused by this rung."
        )
    return {"candidates": candidates, "boosting_dev": boosting_value, "margin": margin, "metric": metric, "k": k}


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required = True, help = "Development setting chosen on development data, e.g. all_lr0.0001")
    parser.add_argument("--device", default = None)
    parser.add_argument("--override", action = "store_true", help = "Skip the development checks (recorded in the output).")
    parser.add_argument("--force", action = "store_true", help = "Run again and keep a record that this is a repeat.")
    args = parser.parse_args()

    previous_runs = 0
    if OUT_PATH.exists():
        if not args.force:
            raise SystemExit(f"{OUT_PATH} already exists. Pass --force to repeat (it is logged).")
        previous_runs = json.loads(OUT_PATH.read_text()).get("run_number", 1)

    with open(REPO_ROOT / "config.yaml") as f:
        v2 = yaml.safe_load(f)["v2"]
    evidence = None if args.override else check_pre_registered_rule(args.tag, v2)

    dev_file = REPO_ROOT / "reports" / f"v2_cnn_ladder_{args.tag}.json"
    if not dev_file.exists():
        raise SystemExit(f"{dev_file} not found.")
    cnn_settings = {**json.loads(dev_file.read_text())["cnn_config"]}
    if args.device:
        cnn_settings["device"] = args.device
    cnn = CNNConfig.from_config(cnn_settings)

    vocabulary = v2["vocabulary"]
    model_config = ModelConfig.from_config(v2["model"])
    window = v2["model"]["smoothing_window"]
    protocol = CalibrationProtocol.from_config(v2)
    primary_k = v2["calibration_repetitions"]
    n_classes = len(vocabulary) + 1
    feature_dir = REPO_ROOT / "data" / "processed" / "features"
    repetition_path = REPO_ROOT / "data" / "processed" / "full" / "windows_repetition.parquet"
    emg_path = REPO_ROOT / "data" / "processed" / "full" / "windows_emg.npy"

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

    W_src, y_src, w_src = thinned_source(emg_path, source.window_index, source.y, model_config)
    base = CNNClassifier(n_classes, cnn).fit(W_src, y_src, w_src)

    results: dict[str, dict[int, dict[str, float]]] = {}
    for subject in v2["final_test_subjects"]:
        mine = np.flatnonzero(target.subject == subject)
        for k in sorted(set(REPORTED_KS) | {primary_k}):
            calibration, evaluation = protocol.masks(target.repetition[mine], k)
            cal, ev = mine[calibration], mine[evaluation]
            if k == 0:
                model = base
            else:
                model = base.adapt(load_windows(emg_path, target.window_index[cal]), target.y[cal])
            proba = model.predict_proba(load_windows(emg_path, target.window_index[ev]))
            record = score_proba(target.y[ev], proba, contiguous_groups(target.window_index[ev]), window, n_classes)
            record["n_eval_windows"] = int(len(ev))
            results.setdefault(f"k{k}", {})[int(subject)] = record

    summary = {
        key: {m: float(np.mean([r[m] for r in per_subject.values()])) for m in METRICS}
        for key, per_subject in results.items()
    }
    out = {
        "run_number": previous_runs + 1,
        "second_look_at_test_subjects": True,
        "note": "The boosting rung was scored on these subjects first (reports/v2_test_results.json).",
        "override_used": bool(args.override),
        "development_evidence": evidence,
        "tag": args.tag,
        "cnn_config": dataclasses.asdict(cnn),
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
        tagline = "  <- primary claim" if key == out["primary"] else ""
        print(f"{key:4s}" + "".join(f"  {m}={summary[key][m]:.3f}" for m in METRICS) + tagline)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
