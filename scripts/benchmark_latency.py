"""
scripts/benchmark_latency.py

CPU inference-latency benchmark for the two models carried to holdout
evaluation: LDA (empirical priors) and the CNN (lr=3e-4). This answers a
different question from accuracy: can either model, run on CPU, keep up
with a real-time myoelectric control loop built on this project's 200ms
window / 50ms step protocol?

Scope and a deliberate limitation, stated up front: this benchmarks
*model inference only*. LDA's real deployment path additionally requires
computing MAV/RMS/WL/SSC from the raw window before prediction; that
feature-extraction step is NOT measured here, since this project's
pipeline consumes precomputed features (build_features.py), not features
computed live. The CNN's raw-signal path has no equivalent extra step.
This makes the comparison optimistic for LDA's true end-to-end latency,
not a flaw in how CNN is measured, and is reported as a caveat rather
than hidden.

Method:
- Forces CPU for both models, even though CNN training used the MPS
  backend. A real embedded prosthetic controller is far closer to a CPU
  than a laptop GPU, and this is the number the project plan actually
  asked for.
- Single-window (batch size 1) latency is the headline metric: a
  real-time controller classifies one incoming window at a time, not a
  batch.
- 20 warm-up calls are discarded before timing starts, so one-time costs
  (lazy imports, allocator warm-up, thread-pool spin-up) are not charged
  against the steady-state number a deployed system would actually see.
- 500 timed repetitions per model report mean, median, p95, and std, not
  a single number. Single-window latency on a laptop is a noisy
  measurement (OS scheduling, thermal state), not something one run
  should be trusted to characterize.
- The 50ms window step used throughout this project (Day 4 preprocessing)
  is the real-time budget being tested against: a model whose p95
  latency does not fit comfortably inside that budget could not keep
  pace with windows arriving from a live sensor stream.

If this script errors on your actual files (a key name, a shape, an
unwrap path that does not match what evaluate_holdout.py already handles
for your real checkpoints), that is expected on a first run against real
data not seen while writing this -- paste the traceback back and it gets
fixed precisely, the same way every other script in this project was
finalized.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cnn_model import SEMGCNN  # noqa: E402

REPORTS_DIR = REPO_ROOT / "reports"
MODELS_DIR = REPO_ROOT / "models"
FEATURES_HOLDOUT = REPO_ROOT / "data" / "processed" / "features" / "holdout.npz"
CNN_INDICES_HOLDOUT = REPO_ROOT / "data" / "processed" / "cnn" / "holdout_indices.npz"
CNN_EMG_PATH = REPO_ROOT / "data" / "processed" / "full" / "windows_emg.npy"

N_WARMUP = 20
N_TIMED = 500
WINDOW_STEP_MS = 50.0  # this project's preprocessing step size (Day 4)


def _unwrap_lda_model(obj):
    """Mirrors evaluate_holdout.py's _unwrap_lda_model: the joblib bundle
    may be a bare estimator or a dict wrapping one."""
    if hasattr(obj, "predict"):
        return obj
    if isinstance(obj, dict):
        for key in ("model", "estimator", "clf", "classifier", "lda", "lda_model"):
            if key in obj and hasattr(obj[key], "predict"):
                return obj[key]
        raise KeyError(
            "Could not find a fitted model under any known key in "
            f"lda_baseline.joblib. Keys present: {list(obj.keys())}"
        )
    raise TypeError(f"Unexpected object type loaded from lda_baseline.joblib: {type(obj)}")


def _unwrap_cnn_state_dict(obj):
    """Finds the model's state_dict inside whatever the checkpoint dict
    actually looks like. Tries the common key names in order."""
    if not isinstance(obj, dict):
        raise TypeError(f"Unexpected object type loaded from CNN checkpoint: {type(obj)}")
    for key in ("model_state_dict", "state_dict", "model"):
        if key in obj:
            return obj[key]
    raise KeyError(
        "Could not find a state_dict under any known key in cnn_lr3e4.pt. "
        f"Keys present: {list(obj.keys())}"
    )


def _time_calls(fn, n_warmup=N_WARMUP, n_timed=N_TIMED):
    for _ in range(n_warmup):
        fn()
    timings_ms = []
    for _ in range(n_timed):
        start = time.perf_counter()
        fn()
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    arr = np.array(timings_ms)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "std_ms": float(arr.std()),
        "n_timed": n_timed,
    }


def benchmark_lda():
    print("Loading LDA model and one holdout feature vector...")
    raw = joblib.load(MODELS_DIR / "lda_baseline.joblib")
    model = _unwrap_lda_model(raw)

    data = np.load(FEATURES_HOLDOUT, allow_pickle=True)
    X = data["X"]
    print(f"  Holdout feature matrix shape: {X.shape}")

    # The saved model expects the 40 non-ZC columns; the holdout matrix
    # has all 50. Drop ZC columns by name, same rule as evaluate_holdout.py.
    # Column names are found by looking for any stored array of 50 strings
    # in the npz, rather than guessing its key name.
    names = None
    for key in data.files:
        if key == "X":
            continue
        arr = data[key]
        if arr.ndim == 1 and arr.shape[0] == X.shape[1] and arr.dtype.kind in ("U", "S", "O"):
            names = [str(n) for n in arr]
            print(f"  Feature column names found under npz key '{key}'")
            break
    if names is None:
        # Not in the npz. Look for a JSON file anywhere under the features
        # and reports folders holding a list of exactly 50 strings.
        for folder in (FEATURES_HOLDOUT.parent, REPORTS_DIR):
            for path in sorted(folder.glob("*.json")):
                try:
                    obj = json.load(open(path))
                except Exception:
                    continue
                candidates = [obj] if isinstance(obj, list) else (
                    [v for v in obj.values() if isinstance(v, list)] if isinstance(obj, dict) else []
                )
                for cand in candidates:
                    if len(cand) == X.shape[1] and all(isinstance(n, str) for n in cand):
                        names = list(cand)
                        print(f"  Feature column names found in {path.name}")
                        break
                if names is not None:
                    break
            if names is not None:
                break

    if names is not None:
        keep_idx = [i for i, n in enumerate(names) if not n.startswith("zc_")]
        print(f"  Keeping {len(keep_idx)} of {len(names)} columns (ZC excluded)")
        x_single = X[0:1][:, keep_idx]  # one window, shape (1, 40)
    else:
        # Column names not recoverable from the files searched. Latency of
        # LDA's fixed-size linear algebra does not depend on the input
        # values, so time a correctly SHAPED (1, 40) input instead. The
        # prediction itself is not meaningful here, only the timing is.
        n_expected = int(getattr(model, "n_features_in_", 40))
        print(
            f"  NOTE: column names not found (npz keys: {data.files}). Using the "
            f"first {n_expected} columns as a correctly shaped stand-in. Timing is "
            "unaffected; predictions from this input are not meaningful."
        )
        x_single = X[0:1][:, :n_expected]

    # The bundle also stores the fitted StandardScaler. Standardization
    # runs on every window in deployment, so it belongs in the timed path.
    scaler = raw.get("scaler") if isinstance(raw, dict) else None
    if scaler is not None and hasattr(scaler, "transform"):
        print("  Fitted scaler found in bundle: included in timed path")

        def _call():
            model.predict(scaler.transform(x_single))
    else:
        print("  No scaler found in bundle: timing model.predict() alone")

        def _call():
            model.predict(x_single)

    result = _time_calls(_call)
    print(f"LDA (CPU, single window): mean {result['mean_ms']:.3f} ms, "
          f"median {result['median_ms']:.3f} ms, p95 {result['p95_ms']:.3f} ms")
    return result


def benchmark_cnn():
    print("Loading CNN checkpoint and one holdout window...")
    device = torch.device("cpu")
    raw = torch.load(MODELS_DIR / "cnn_lr3e4.pt", map_location=device)
    state_dict = _unwrap_cnn_state_dict(raw)

    # 10 sEMG channels, 41 classes; default pool_positions=1 matches
    # cnn_lr3e4's training config. A wrong value here fails loudly in
    # load_state_dict below (shape mismatch), not silently.
    model = SEMGCNN(n_channels=10, n_classes=41)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    indices = np.load(CNN_INDICES_HOLDOUT)
    emg = np.load(CNN_EMG_PATH, mmap_mode="r")
    window_idx = int(indices["window_index"][0])
    window = np.asarray(emg[window_idx], dtype=np.float32)  # shape (20, 10): time x channels
    print(f"  Raw window shape before transpose: {window.shape}")
    window = window.T  # shape (10, 20): channels x time, matching SEMGCNN's expected input
    x = torch.from_numpy(np.ascontiguousarray(window)).unsqueeze(0).to(device)  # (1, 10, 20)

    # Per-channel normalization is intentionally skipped: this benchmark
    # measures inference *time*, not output correctness, and a cheap
    # elementwise standardization step does not meaningfully change
    # forward-pass latency either way.

    def _call():
        with torch.no_grad():
            model(x)

    result = _time_calls(_call)
    print(f"CNN (CPU, single window): mean {result['mean_ms']:.3f} ms, "
          f"median {result['median_ms']:.3f} ms, p95 {result['p95_ms']:.3f} ms")
    return result


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    lda_result = benchmark_lda()
    cnn_result = benchmark_cnn()

    out = {
        "window_step_ms": WINDOW_STEP_MS,
        "n_warmup": N_WARMUP,
        "n_timed": N_TIMED,
        "lda_empirical_priors": lda_result,
        "cnn_lr3e4": cnn_result,
        "note": (
            "Model inference only, CPU (LDA includes scaler.transform if the bundle stored one). LDA's real deployment path additionally "
            "requires live MAV/RMS/WL/SSC feature extraction from the raw window, "
            "not measured here since this pipeline consumes precomputed features. "
            "The CNN's raw-signal path has no equivalent extra step."
        ),
    }
    with open(REPORTS_DIR / "latency_benchmark.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nWrote reports/latency_benchmark.json")

    budget = WINDOW_STEP_MS
    print(f"\nReal-time budget check (window step = {budget:.0f} ms):")
    for name, result in [("LDA", lda_result), ("CNN", cnn_result)]:
        headroom = budget - result["p95_ms"]
        if headroom > budget * 0.5:
            verdict = "comfortably inside budget"
        elif headroom > 0:
            verdict = "inside budget, limited headroom"
        else:
            verdict = "OUTSIDE budget"
        print(f"  {name}: p95 {result['p95_ms']:.3f} ms -> {verdict} "
              f"({headroom:+.3f} ms headroom)")


if __name__ == "__main__":
    main()
