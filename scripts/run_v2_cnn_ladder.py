"""
The CNN rung of the v2 ladder, on the DEVELOPMENT subjects only.

Same 24 people, same subject-grouped 6 folds, same calibration protocol and
metrics as scripts/run_v2_ladder.py, so the numbers sit next to the boosting
rungs. The final test subjects are never loaded (src.v2_data refuses 'test').

Needs PyTorch (not installed in the analysis VM; run this on the machine you
trained the v1 CNN on).

Pre-registered search (V2_PROTOCOL.md, "CNN rung"): at most these four settings,
chosen by development macro-F1 at k = 5, nothing else is tuned:
    --scope all  --finetune-lr 1e-4        --scope all  --finetune-lr 1e-3
    --scope head --finetune-lr 1e-4        --scope head --finetune-lr 1e-3

Usage:
    python scripts/run_v2_cnn_ladder.py --smoke                 # about a minute: one fold, one person, k = 3
    python scripts/run_v2_cnn_ladder.py --scope all --finetune-lr 1e-4        # all folds, cached per fold
    python scripts/run_v2_cnn_ladder.py --scope all --finetune-lr 1e-4 --fold 2
    python scripts/run_v2_cnn_ladder.py --scope all --finetune-lr 1e-4 --collect
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# PyTorch must be imported before scikit-learn: with scikit-learn loaded first, CNN training
# segfaults in batch-norm on macOS/conda (scripts/diagnose_torch.py). OMP_NUM_THREADS=1 also avoids it.
import torch  # noqa: F401
import numpy as np
import yaml
from sklearn.model_selection import GroupKFold

from src.calibration import CalibrationProtocol
from src.cnn_ladder import run_fold
from src.cnn_v2 import CNNClassifier, CNNConfig, load_windows
from src.hierarchical import ModelConfig
from src.v2_data import build_arrays

CALIBRATION_KS = (1, 3, 5, 7)
METRICS = ["macro_f1", "balanced_accuracy", "accuracy", "gesture_accuracy", "gesture_macro_f1"]


def tag_for(cnn: CNNConfig) -> str:
    return f"{cnn.finetune_scope}_lr{cnn.finetune_lr:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scope", choices = ["all", "head"], default = None)
    parser.add_argument("--finetune-lr", type = float, default = None)
    parser.add_argument("--device", default = None, help = "auto (default), cpu, mps or cuda")
    parser.add_argument("--fold", type = int, default = None)
    parser.add_argument("--collect", action = "store_true")
    parser.add_argument("--smoke", action = "store_true", help = "One fold, one person, k = 3, 1 epoch; writes nothing.")
    args = parser.parse_args()

    with open(REPO_ROOT / "config.yaml") as f:
        v2 = yaml.safe_load(f)["v2"]
    overrides = {"finetune_scope": args.scope, "finetune_lr": args.finetune_lr, "device": args.device}
    cnn_settings = {**v2["cnn"], **{k: v for k, v in overrides.items() if v is not None}}
    if args.smoke:
        cnn_settings.update(pretrain_epochs = 1, finetune_epochs = 1)
    cnn = CNNConfig.from_config(cnn_settings)
    tag = tag_for(cnn)

    vocabulary = v2["vocabulary"]
    model_config = ModelConfig.from_config(v2["model"])
    window = v2["model"]["smoothing_window"]
    protocol = CalibrationProtocol.from_config(v2)
    n_classes = len(vocabulary) + 1
    emg_path = REPO_ROOT / "data" / "processed" / "full" / "windows_emg.npy"

    data = build_arrays(
        feature_dir = REPO_ROOT / "data" / "processed" / "features",
        repetition_path = REPO_ROOT / "data" / "processed" / "full" / "windows_repetition.parquet",
        splits = ["train", "validation", "holdout"],
        vocabulary = vocabulary,
        subjects = v2["development_subjects"],
    )
    # Same call as scripts/run_v2_ladder.py, so the folds contain the same people.
    folds = list(GroupKFold(n_splits = v2["cv_folds"]).split(data.X, data.y, groups = data.subject))
    print(f"CNN setting {tag}: {dataclasses.asdict(cnn)}")

    def one_fold(index: int, **kwargs):
        source, target = folds[index]
        return run_fold(
            data = data, source = source, target = target, protocol = protocol,
            model_config = model_config, smoothing_window = window, n_classes = n_classes,
            make_classifier = lambda: CNNClassifier(n_classes, cnn),
            load_windows = lambda rows: load_windows(emg_path, rows), **kwargs,
        )

    if args.smoke:
        started = time.time()
        results = one_fold(0, ks = (3,), only_first_subject = True)
        for rung, per_subject in results.items():
            for subject, scores in per_subject.items():
                print(f"{rung:22s} subject {subject}: " + "  ".join(f"{m}={scores[m]:.3f}" for m in METRICS))
        print(f"Smoke run finished in {time.time() - started:.0f}s. Nothing was written; numbers from 1 epoch mean nothing.")
        return

    cache_dir = REPO_ROOT / "reports" / "v2_cnn_folds" / tag
    cache_dir.mkdir(parents = True, exist_ok = True)
    started = time.time()
    wanted = [args.fold] if args.fold is not None else range(len(folds))
    for fold in ([] if args.collect else wanted):
        cache_path = cache_dir / f"fold{fold}.json"
        if cache_path.exists():
            print(f"fold {fold} already cached, skipping")
            continue
        results = one_fold(fold, ks = CALIBRATION_KS)
        cache_path.write_text(json.dumps(results))
        print(f"fold {fold + 1}/{len(folds)} done ({time.time() - started:.0f}s)", flush = True)

    cached = sorted(cache_dir.glob("fold*.json"))
    if len(cached) < len(folds):
        print(f"{len(cached)}/{len(folds)} folds cached; run the remaining folds, then --collect.")
        return
    results: dict[str, dict[int, dict[str, float]]] = {}
    for path in cached:
        for rung, per_subject in json.loads(path.read_text()).items():
            results.setdefault(rung, {}).update({int(k): v for k, v in per_subject.items()})

    summary = {
        rung: {
            m: {"mean": float(np.mean([r[m] for r in per_subject.values()])),
                "std": float(np.std([r[m] for r in per_subject.values()]))}
            for m in METRICS
        }
        for rung, per_subject in results.items()
    }
    boosting_path = REPO_ROOT / "reports" / "v2_ladder_results.json"
    boosting = json.loads(boosting_path.read_text())["summary"] if boosting_path.exists() else {}
    print(f"\n{'rung':26s}" + "".join(f"{m:>20s}" for m in METRICS))
    for rung, row in summary.items():
        print(f"{rung:26s}" + "".join(f"{row[m]['mean']:20.3f}" for m in METRICS))
        twin = rung.replace("cnn_calibrated", "hier_calibrated").replace("cnn_zero_shot", "hier_zero_shot_smoothed")
        if twin in boosting:
            print(f"{'  boosting ' + twin[-6:]:26s}" + "".join(f"{boosting[twin][m]['mean']:20.3f}" for m in METRICS))

    out = {
        "tag": tag,
        "cnn_config": dataclasses.asdict(cnn),
        "protocol": {
            "vocabulary": vocabulary,
            "evaluation_repetitions": list(protocol.evaluation_repetitions),
            "calibration_order": list(protocol.calibration_order),
            "smoothing_window": window,
            "cv_folds": len(folds),
            "n_subjects": int(len(np.unique(data.subject))),
        },
        "summary": summary,
        "per_subject": results,
    }
    out_path = REPO_ROOT / "reports" / f"v2_cnn_ladder_{tag}.json"
    out_path.write_text(json.dumps(out, indent = 2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
