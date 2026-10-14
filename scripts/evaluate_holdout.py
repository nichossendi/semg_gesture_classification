"""
Final held-out evaluation.

Runs the two models the modeling investigation settled on, LDA
(empirical priors) and the raw-signal CNN (lr = 3e-4), on the holdout
split, and ONLY on holdout. Every decision up to this point (feature
exclusion, priors, class weighting, learning rate, pooling strategy) was
made using train/validation/test; holdout has not influenced a single
one of those choices. This script is the first and only time it gets
looked at.

Data-layout assumptions (check these against your actual repo and adjust
the constants below if anything differs, everything downstream only
depends on getting the right arrays out of these files):

- data/processed/features/holdout.npz holds arrays "X", "y", "subject",
  matching whatever layout train_lda_baseline.py / train_linearsvc_baseline.py
  already load from the other three splits.
- data/processed/features/label_encoding.json and feature_columns.json
  are the files build_features.py wrote.
- data/processed/cnn/holdout_indices.npz holds "window_index", "label_id",
  "subject" (per prepare_cnn_splits.py) and
  data/processed/cnn/normalization_stats.json holds "channel_mean" /
  "channel_std" (train-only stats, also from prepare_cnn_splits.py).
- models/lda_baseline.joblib and models/cnn_lr3e4.pt are the two
  checkpoints MODELING.md names as the recommendation.
- data/processed/windows_emg.npy is the full memory-mapped EMG array
  from run_windowing.py, update CNN_EMG_PATH below if it lives
  somewhere else in your repo.

Usage (from the repo root):
    python scripts/evaluate_holdout.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# When this script is run directly (`python scripts/evaluate_holdout.py`),
# Python only puts scripts/ on sys.path, not the repo root, so src/, a
# sibling directory, is not importable without this. Must come before the
# `from src.*` imports below. (Same fix needed earlier for run_windowing.py.)
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.cnn_dataset import EMGWindowDataset
from src.cnn_model import SEMGCNN
from src.evaluation import (
    build_final_results_table,
    collapse_confusion_matrix,
    score_predictions,
)

FEATURES_DIR = REPO_ROOT / "data" / "processed" / "features"
CNN_DIR = REPO_ROOT / "data" / "processed" / "cnn"
CNN_EMG_PATH = REPO_ROOT / "data" / "processed" / "full" / "windows_emg.npy"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

LDA_MODEL_PATH = MODELS_DIR / "lda_baseline.joblib"
CNN_CHECKPOINT_PATH = MODELS_DIR / "cnn_lr3e4.pt"
LABEL_ENCODING_PATH = FEATURES_DIR / "label_encoding.json"
FEATURE_COLUMNS_PATH = FEATURES_DIR / "feature_columns.json"
CNN_NORMALIZATION_PATH = CNN_DIR / "normalization_stats.json"

def load_label_names() -> dict[int, str]:
    with open(LABEL_ENCODING_PATH) as f:
        encoding = json.load(f)
    if "label_to_id" in encoding:  # defensive against a wrapped format
        encoding = encoding["label_to_id"]
    return {v: k for k, v in encoding.items()}

def load_feature_split(name: str):
    data = np.load(FEATURES_DIR / f"{name}.npz")
    return data["X"], data["y"], data["subject"]

def _unwrap_lda_model(loaded):
    """
    train_lda_baseline.py saved more than a bare estimator,
    models/lda_baseline.joblib loads as a dict (almost certainly bundled
    with metadata like saved_model_priors, per MODELING.md). Rather than
    guess the wrapper key again and risk a third blind guess, try the
    common names and fail loudly with the real keys if none match, so
    the next fix (if needed) is a one line change instead of another
    round trip.
    """
    if hasattr(loaded, "predict"):
        return loaded
    if isinstance(loaded, dict):
        for key in ("model", "estimator", "clf", "classifier", "lda", "lda_model"):
            candidate = loaded.get(key)
            if candidate is not None and hasattr(candidate, "predict"):
                return candidate
        raise KeyError(
            "models/lda_baseline.joblib loaded as a dict, but none of the "
            f"expected keys hold a fitted model. Actual keys: {sorted(loaded.keys())}. "
            "Tell me which key holds the model and I will fix _unwrap_lda_model()."
        )
    raise TypeError(
        f"models/lda_baseline.joblib loaded as {type(loaded)!r}, which has no "
        ".predict method and is not a dict either."
    )

def evaluate_lda(label_names: dict[int, str]):
    print("Loading LDA model and holdout features...")
    model = _unwrap_lda_model(joblib.load(LDA_MODEL_PATH))

    with open(FEATURE_COLUMNS_PATH) as f:
        feature_columns = json.load(f)

    # Exclude zc_ (zero-crossing) columns directly by name, matching the
    # exclude_prefixes = ("zc_",) convention used everywhere else in the
    # project (ZC was confirmed structurally degenerate).
    # Filtering here directly, instead of going through
    # select_feature_columns(), sidesteps a real bug: that function's
    # actual return shape is not something this script can see or verify
    # from this session, and a wrong guess about it would silently
    # select the wrong feature columns rather than raising a clear
    # error. A plain prefix filter over the raw column-name list
    # preserves the original column order (just drops the zc_ entries),
    # which matches how the LDA model was trained. sklearn does not
    # validate feature *meaning*, only dimensionality, so getting the
    # order wrong here would silently produce garbage predictions
    # instead of an error, which is the one failure mode worth being
    # careful about.
    keep_idx = [i for i, name in enumerate(feature_columns) if not name.startswith("zc_")]

    X_holdout, y_holdout, subject_holdout = load_feature_split("holdout")
    X_holdout = X_holdout[:, keep_idx]

    y_pred = model.predict(X_holdout)

    # Persisted for error analysis, which needs the raw
    # per-window predictions (to build confusion-derived stats like
    # top_confusions_for_class) rather than the summary classification
    # report alone. The original run did not save these.
    np.savez(
        REPORTS_DIR / "holdout_predictions_lda.npz",
        y_true = y_holdout, y_pred = y_pred, subject = subject_holdout,
    )

    return score_predictions(y_holdout, y_pred, subject_holdout, label_names, "lda_empirical_priors")

def _unwrap_cnn_checkpoint(checkpoint):
    """
    Mirrors _unwrap_lda_model's caution: train_cnn.py's checkpoint dict
    might use a different key than "model_state_dict" for the actual
    state dict (e.g. "state_dict"), given the LDA file turned out to be
    bundled differently than assumed. Tries the common names, then
    falls back to treating the dict itself as the state dict only if
    every value in it looks like a tensor (a real state dict's values
    are all tensors), otherwise fails loudly with the real keys rather
    than feeding load_state_dict() something nonsensical.
    """
    if not isinstance(checkpoint, dict):
        return checkpoint, 1  # assume checkpoint itself is directly loadable

    for key in ("model_state_dict", "state_dict", "model"):
        if key in checkpoint:
            return checkpoint[key], checkpoint.get("pool_positions", 1)

    if all(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint, 1  # the dict itself IS the state dict

    raise KeyError(
        "models/cnn_lr3e4.pt loaded as a dict, but none of the expected "
        "keys hold a state dict and its values are not all tensors either. "
        f"Actual keys: {sorted(checkpoint.keys())}. Tell me which key holds "
        "the state dict and I will fix _unwrap_cnn_checkpoint()."
    )

def evaluate_cnn(label_names: dict[int, str]):
    print("Loading CNN checkpoint and holdout windows...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(CNN_CHECKPOINT_PATH, map_location = device, weights_only = False)
    state_dict, pool_positions = _unwrap_cnn_checkpoint(checkpoint)

    with open(CNN_NORMALIZATION_PATH) as f:
        norm_stats = json.load(f)
    channel_mean = np.asarray(norm_stats["channel_mean"], dtype = np.float32)
    channel_std = np.asarray(norm_stats["channel_std"], dtype = np.float32)

    model = SEMGCNN(n_channels = 10, n_classes = len(label_names), pool_positions = pool_positions)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    holdout = np.load(CNN_DIR / "holdout_indices.npz")
    dataset = EMGWindowDataset(
        CNN_EMG_PATH,
        holdout["window_index"],
        holdout["label_id"],
        channel_mean = channel_mean,
        channel_std = channel_std,
    )
    loader = DataLoader(dataset, batch_size = 512, shuffle = False, num_workers = 2)

    all_preds, all_true = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            logits = model(batch_x.to(device))
            all_preds.append(logits.argmax(dim = 1).cpu().numpy())
            all_true.append(batch_y.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_true)
    return score_predictions(y_true, y_pred, holdout["subject"], label_names, "cnn_lr3e4")

def plot_confusion_matrix(cm, tick_labels, title, out_path, log_scale = True):
    fig, ax = plt.subplots(figsize = (14, 12))
    display_cm = np.log1p(cm) if log_scale else cm
    im = ax.imshow(display_cm, cmap = "viridis", aspect = "auto")
    ax.set_xticks(range(len(tick_labels)))
    ax.set_yticks(range(len(tick_labels)))
    ax.set_xticklabels(tick_labels, rotation = 90, fontsize = 6)
    ax.set_yticklabels(tick_labels, fontsize = 6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title}{' (log1p scale)' if log_scale else ''}")
    fig.colorbar(im, ax = ax, label = "log1p(count)" if log_scale else "count")
    fig.tight_layout()
    fig.savefig(out_path, dpi = 150)
    plt.close(fig)

def print_per_subject_comparison(lda_results, cnn_results):
    print("\nPer-subject macro-F1 on holdout (LDA vs CNN):")
    all_subjects = sorted(
        set(lda_results["per_subject"]) | set(cnn_results["per_subject"]), key = int
    )
    print(f"{'subject':>8} {'lda_macro_f1':>14} {'cnn_macro_f1':>14}")
    for s in all_subjects:
        lda_f1 = lda_results["per_subject"].get(s, {}).get("macro_f1", "N/A")
        cnn_f1 = cnn_results["per_subject"].get(s, {}).get("macro_f1", "N/A")
        print(f"{s:>8} {lda_f1!s:>14} {cnn_f1!s:>14}")

def load_existing_results(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)

def main():
    REPORTS_DIR.mkdir(parents = True, exist_ok = True)
    FIGURES_DIR.mkdir(parents = True, exist_ok = True)

    label_names = load_label_names()

    print("=" * 70)
    print("LDA (empirical priors) - holdout evaluation")
    print("=" * 70)
    lda_results, lda_cm, target_names = evaluate_lda(label_names)
    print(f"Accuracy: {lda_results['accuracy']:.4f}  Macro-F1: {lda_results['macro_f1']:.4f}")

    print("\n" + "=" * 70)
    print("CNN (lr = 3e-4) - holdout evaluation")
    print("=" * 70)
    cnn_results, cnn_cm, _ = evaluate_cnn(label_names)
    print(f"Accuracy: {cnn_results['accuracy']:.4f}  Macro-F1: {cnn_results['macro_f1']:.4f}")

    with open(REPORTS_DIR / "holdout_lda_results.json", "w") as f:
        json.dump(lda_results, f, indent = 2)
    with open(REPORTS_DIR / "holdout_cnn_results.json", "w") as f:
        json.dump(cnn_results, f, indent = 2)

    # Persisted as data, not just as the PNGs below, so error
    # analysis can look at confusion direction (what each model predicts
    # INSTEAD of the true label) without re-running inference. target_names
    # is identical for both models (same label_names dict feeds both), so
    # it only needs saving once.
    np.save(REPORTS_DIR / "holdout_lda_confusion_matrix.npy", lda_cm)
    np.save(REPORTS_DIR / "holdout_cnn_confusion_matrix.npy", cnn_cm)
    with open(REPORTS_DIR / "holdout_target_names.json", "w") as f:
        json.dump(target_names, f, indent = 2)

    plot_confusion_matrix(
        lda_cm, target_names, "LDA holdout confusion matrix",
        FIGURES_DIR / "holdout_confusion_lda.png",
    )
    plot_confusion_matrix(
        cnn_cm, target_names, "CNN holdout confusion matrix",
        FIGURES_DIR / "holdout_confusion_cnn.png",
    )

    lda_collapsed, groups = collapse_confusion_matrix(lda_cm, target_names)
    cnn_collapsed, _ = collapse_confusion_matrix(cnn_cm, target_names)
    plot_confusion_matrix(
        lda_collapsed, groups, "LDA holdout confusion (exercise-level)",
        FIGURES_DIR / "holdout_confusion_lda_exercise.png", log_scale = False,
    )
    plot_confusion_matrix(
        cnn_collapsed, groups, "CNN holdout confusion (exercise-level)",
        FIGURES_DIR / "holdout_confusion_cnn_exercise.png", log_scale = False,
    )

    print_per_subject_comparison(lda_results, cnn_results)

    lda_val = load_existing_results(REPORTS_DIR / "lda_baseline_results.json")
    cnn_val = load_existing_results(REPORTS_DIR / "cnn_lr3e4_results.json")
    table = build_final_results_table(lda_val, cnn_val, lda_results, cnn_results)

    summary_md = f"""# Final Holdout Evaluation

Generated by `scripts/evaluate_holdout.py`. This is the first and only
evaluation in the project that touches the holdout split.

## Results

{table}

(If a validation column above reads "N/A", `build_final_results_table`
guessed the wrong key name against your existing results JSON, open
reports/lda_baseline_results.json / cnn_lr3e4_results.json and either
tell me the right key or fill the cell in by hand.)

## Band check

The modeling investigation found 12 independent configurations
all converging to ~0.10-0.13 macro-F1. Holdout macro-F1 here:
- LDA: {lda_results['macro_f1']}
- CNN: {cnn_results['macro_f1']}

[ TODO: state plainly whether these fall inside or outside that band. ]

## Subject pattern check

Per-subject macro-F1 on holdout is printed above and saved under
"per_subject" in both holdout_*_results.json files.

[ TODO: does the subject-23-weakest / subject-16-strongest pattern
replicate on holdout, or was it specific to how train/val/test
happened to be split? ]

## Interpretation

[ TODO: one honest paragraph, does holdout confirm the investigation's
conclusion that the 41-class/200ms/10-channel task definition, not model
choice, is the limiting factor? This is the one number in the whole
project that cannot be second-guessed as tuned on, so it is worth being
precise here rather than diplomatic. ]
"""
    with open(REPORTS_DIR / "HOLDOUT_RESULTS.md", "w") as f:
        f.write(summary_md)

    print("\nWrote reports/holdout_lda_results.json")
    print("Wrote reports/holdout_cnn_results.json")
    print("Wrote reports/holdout_lda_confusion_matrix.npy")
    print("Wrote reports/holdout_cnn_confusion_matrix.npy")
    print("Wrote reports/holdout_target_names.json")
    print("Wrote reports/HOLDOUT_RESULTS.md (fill in the TODOs)")
    print("Wrote confusion matrix figures to reports/figures/")

if __name__ == "__main__":
    main()