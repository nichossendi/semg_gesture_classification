"""
Train and evaluate the raw signal CNN baseline.

Usage:
    python scripts/train_cnn.py --cnn-dir data/processed/cnn --windows-dir data/processed/full \\
        --out reports --epochs 30 --class-weighting none

    # Fast correctness check before committing to a real run (see previous handoff notes):
    python scripts/train_cnn.py --cnn-dir data/processed/cnn --windows-dir data/processed/full \\
        --out reports --epochs 2 --limit-train 20000 --limit-val 5000 --class-weighting none

Why this exists: model family (LDA, QDA, LinearSVC, a shared-covariance generative,
a per-class-covariance generative, and a margin-based discriminative method,
all landed within a 0.0243 macro-F1 band) was ruled out as the explanation for the
~0.08-0.12 macro-F1 ceiling, leaving the hand-crafted features (MAV/RMS/WL/SSC)
as the remaining explanation by elimination. This script tests that directly:
a CNN over the raw windowed signal, learning its own features instead of using those four.
If it also caps out in the same band, the features were never the real
bottleneck either, and that would be the more important, if less convenient,
finding to report honestly.

Unlike the classical baselines (cheap enough to fit both a weighted and
unweighted variant every run), CNN training is expensive enough per
epoch that this script runs ONE class-weighting configuration per
invocation (--class-weighting {none,balanced}), not both automatically.
The handoff recommends a short, cheap smoke-test comparison of both
(few epochs, --limit-train/--limit-val) before committing to a long real
run of whichever looks more promising, the same "cheap check before the
expensive run" discipline as the 2-subject smoke test, just adapted
because this step cannott be run twice for free the way LDA/QDA/LinearSVC
could.

Checkpointing and early stopping are both driven by validation macro-F1,
not accuracy. macro-F1 has been the metric that actually matters in
this project and accuracy alone would let a CNN that mostly just learns
to predict "rest" look like it's improving.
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from src.baselines import per_subject_accuracy  # noqa: E402
from src.cnn_dataset import EMGWindowDataset  # noqa: E402
from src.cnn_model import SEMGCNN, count_parameters  # noqa: E402

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def load_split_npz(cnn_dir: Path, split_name: str) -> dict[str, np.ndarray]:
    data = np.load(cnn_dir / f"{split_name}_indices.npz")
    return {key: data[key] for key in data.files}

def maybe_limit(
    window_index: np.ndarray, label_id: np.ndarray, subject: np.ndarray, limit: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministically subsample a split for a fast smoke test.

    Random, not the first N rows, windows_metadata.parquet is grouped by
    run, so the first N rows of a split could easily be a handful of
    subjects/classes only, which would smoke-test nothing useful about
    class coverage.
    """
    if limit is None or limit >= len(window_index):
        return window_index, label_id, subject
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(window_index), size = limit, replace = False)
    chosen.sort()
    return window_index[chosen], label_id[chosen], subject[chosen]

def compute_class_weights(label_id: np.ndarray, n_classes: int, *, weight_cap: float | None) -> torch.Tensor:
    """
    sklearn's 'balanced' formula: total / (n_classes * count[c]).

    weight_cap, if given, clips the ratio between the largest and
    smallest weight, the real data's class counts span roughly a 75x
    range (rest ~746k vs. some active classes ~10-16k in train), so an
    uncapped weight could put a large multiple of gradient signal onto
    the rarest classes relative to how much real information they carry.
    Left uncapped by default since no class here is pathologically thin
    (smallest training class still had 10k+ samples as of the previous
    pre-flight check), exposed as a tuning knob for later, not applied
    silently.
    """
    counts = np.bincount(label_id, minlength = n_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(
            f"Class id(s) {missing} have zero training samples, class weighting "
            "would divide by zero. Check the label encoding against this split."
        )
    weights = counts.sum() / (n_classes * counts)
    if weight_cap is not None:
        max_allowed = weights.min() * weight_cap
        weights = np.minimum(weights, max_allowed)
    return torch.tensor(weights, dtype = torch.float32)

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    """One pass over `loader`. Training if optimizer is given, eval otherwise."""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(is_train):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking = True)
            batch_y = batch_y.to(device, non_blocking = True)

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Loss is {loss.item()} (not finite), training has diverged. "
                    "This usually means the learning rate is too high or a bad batch "
                    "slipped through. Re-run with a lower --lr rather than trusting "
                    "anything downstream of this point."
                )

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            total_samples += batch_x.size(0)

    return total_loss / total_samples

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_predictions = []
    all_labels = []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking = True)
        logits = model(batch_x)
        predictions = logits.argmax(dim = 1).cpu().numpy()
        all_predictions.append(predictions)
        all_labels.append(batch_y.numpy())
    return np.concatenate(all_predictions), np.concatenate(all_labels)

def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cnn-dir", type = Path, required = True, help = "Output of scripts/prepare_cnn_splits.py")
    parser.add_argument("--windows-dir", type = Path, required = True, help = "Output of scripts/run_windowing.py")
    parser.add_argument("--out", type = Path, default = Path("reports"))
    parser.add_argument("--epochs", type = int, default = 30)
    parser.add_argument("--batch-size", type = int, default = 256)
    parser.add_argument("--lr", type = float, default = 1e-3)
    parser.add_argument("--weight-decay", type = float, default = 1e-4)
    parser.add_argument("--dropout", type = float, default = 0.3)
    parser.add_argument(
        "--pool-positions", type = int, default = 1,
        help = "1 = global average pooling (default). 5 = no averaging away of timing "
             "information at all at this project's window size (fully-flattened final feature "
             "map). See src/cnn_model.py's module docstring for the trade-off.",
    )
    parser.add_argument("--class-weighting", choices = ["none", "balanced"], default = "none")
    parser.add_argument("--weight-cap", type = float, default = None, help = "See compute_class_weights docstring.")
    parser.add_argument("--patience", type = int, default = 5, help = "Early-stop after this many epochs with no validation macro-F1 improvement.")
    parser.add_argument("--num-workers", type = int, default = 2)
    parser.add_argument("--seed", type = int, default = 0)
    parser.add_argument("--limit-train", type = int, default = None, help = "Subsample the train split for a fast smoke test.")
    parser.add_argument("--limit-val", type = int, default = None, help = "Subsample the validation split for a fast smoke test.")
    parser.add_argument("--run-name", type = str, default = None, help = "Defaults to --class-weighting; used to name the saved model/results files.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_name = args.run_name or f"cnn_{args.class_weighting}"
    device = pick_device()
    print(f"Device: {device}")

    cnn_dir = REPO_ROOT / args.cnn_dir
    windows_dir = REPO_ROOT / args.windows_dir
    emg_path = windows_dir / "windows_emg.npy"

    with open(cnn_dir / "normalization_stats.json") as f:
        stats = json.load(f)
    channel_mean = np.array(stats["channel_mean"], dtype = np.float32)
    channel_std = np.array(stats["channel_std"], dtype = np.float32)
    n_channels = stats["n_channels"]

    with open(cnn_dir / "label_encoding.json") as f:
        label_encoding = json.load(f)
    n_classes = len(label_encoding)
    print(f"{n_classes} classes, {n_channels} channels, window_samples = {stats['window_samples']}")

    train = load_split_npz(cnn_dir, "train")
    validation = load_split_npz(cnn_dir, "validation")

    train_window_index, train_label_id, train_subject = maybe_limit(
        train["window_index"], train["label_id"], train["subject"], args.limit_train, args.seed
    )
    val_window_index, val_label_id, val_subject = maybe_limit(
        validation["window_index"], validation["label_id"], validation["subject"], args.limit_val, args.seed
    )
    print(f"Train windows: {len(train_window_index):,} (full split: {len(train['window_index']):,})")
    print(f"Validation windows: {len(val_window_index):,} (full split: {len(validation['window_index']):,})")

    train_dataset = EMGWindowDataset(
        emg_path, train_window_index, train_label_id, channel_mean = channel_mean, channel_std = channel_std
    )
    val_dataset = EMGWindowDataset(
        emg_path, val_window_index, val_label_id, channel_mean = channel_mean, channel_std = channel_std
    )

    # drop_last = True on train: verified directly (see handoff notes)
    # that this architecture's BatchNorm1d layers do NOT actually crash on
    # a batch of 1. Every one sits before the final length-1 pool, so
    # there's always more than one spatial position to compute statistics
    # over even with batch size 1. Kept anyway for a real but smaller
    # reason: with this dataset's severe class imbalance, a stray
    # undersized final batch has a meaningfully higher chance of being a
    # single rare-class example, producing one unusually noisy gradient
    # step per epoch for no benefit, not a correctness issue, a mild
    # training-stability one.
    train_loader = DataLoader(
        train_dataset, batch_size = args.batch_size, shuffle = True, drop_last = True,
        num_workers = args.num_workers, persistent_workers = args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size = args.batch_size, shuffle = False, drop_last = False,
        num_workers = args.num_workers, persistent_workers = args.num_workers > 0,
    )

    model = SEMGCNN(n_channels, n_classes, dropout = args.dropout, pool_positions = args.pool_positions).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    if args.class_weighting == "balanced":
        class_weights = compute_class_weights(train_label_id, n_classes, weight_cap = args.weight_cap).to(device)
        print(f"Class weights (balanced): min = {class_weights.min().item():.3f} max = {class_weights.max().item():.3f}")
    else:
        class_weights = None
    criterion = nn.CrossEntropyLoss(weight = class_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr = args.lr, weight_decay = args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = "max", factor = 0.5, patience = 2)

    history = []
    best_val_macro_f1 = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    model_dir = REPO_ROOT / "models"
    model_dir.mkdir(parents = True, exist_ok = True)
    checkpoint_path = model_dir / f"{run_name}.pt"

    total_t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        train_seconds = time.time() - t0

        t0 = time.time()
        val_predictions, val_labels = evaluate(model, val_loader, device)
        val_accuracy = float(np.mean(val_predictions == val_labels))
        val_macro_f1 = float(f1_score(val_labels, val_predictions, average = "macro"))
        eval_seconds = time.time() - t0

        scheduler.step(val_macro_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:>3}/{args.epochs}  train_loss = {train_loss:.4f}  "
            f"val_accuracy = {val_accuracy:.4f}  val_macro_f1 = {val_macro_f1:.4f}  "
            f"lr = {current_lr:.2e}  ({train_seconds:.1f}s train / {eval_seconds:.1f}s eval)"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_macro_f1,
                "lr": current_lr,
                "train_seconds": train_seconds,
                "eval_seconds": eval_seconds,
            }
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "n_channels": n_channels,
                    "n_classes": n_classes,
                    "dropout": args.dropout,
                    "pool_positions": args.pool_positions,
                    # Stored as tensors, not raw numpy arrays: PyTorch 2.6+
                    # defaults torch.load to weights_only = True, which
                    # refuses to unpickle numpy objects embedded in a
                    # checkpoint dict (hit directly while verifying this
                    # script - see handoff notes). Tensors are on the
                    # safe-globals allowlist, so this keeps the secure
                    # default working instead of needing weights_only = False
                    # on every load.
                    "channel_mean": torch.from_numpy(channel_mean),
                    "channel_std": torch.from_numpy(channel_std),
                    "epoch": epoch,
                    "val_macro_f1": val_macro_f1,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"\nNo validation macro-F1 improvement for {args.patience} epochs - stopping early.")
                break

    total_seconds = time.time() - total_t0
    print(f"\nBest epoch: {best_epoch} (val_macro_f1 = {best_val_macro_f1:.4f})")
    print(f"Saved best checkpoint to {checkpoint_path}")
    print(f"Total wall time: {total_seconds / 60:.1f} min")

    # Per-subject breakdown from the BEST checkpoint, not the last epoch,
    # reloads it rather than reusing in-memory weights so the saved
    # checkpoint and the reported numbers can never silently diverge.
    best_checkpoint = torch.load(checkpoint_path, map_location = device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    val_predictions, val_labels = evaluate(model, val_loader, device)
    val_per_subject = per_subject_accuracy(val_labels, val_predictions, val_subject)
    print("Validation accuracy per subject (best checkpoint):")
    for subject_id, accuracy in val_per_subject.items():
        print(f"  subject {subject_id}: {accuracy:.4f}")

    args.out.mkdir(parents = True, exist_ok = True)
    results = {
        "run_name": run_name,
        "device": str(device),
        "class_weighting": args.class_weighting,
        "model_parameters": count_parameters(model),
        "config": vars(args) | {"cnn_dir": str(args.cnn_dir), "windows_dir": str(args.windows_dir), "out": str(args.out)},
        "n_train_windows_used": len(train_window_index),
        "n_val_windows_used": len(val_window_index),
        "history": history,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "final_val_accuracy_per_subject": val_per_subject,
        "total_seconds": total_seconds,
        "checkpoint_path": str(checkpoint_path),
    }
    results_path = REPO_ROOT / args.out / f"{run_name}_results.json"
    results_path.write_text(json.dumps(results, indent = 2))
    print(f"Saved results to {results_path}")

if __name__ == "__main__":
    main()