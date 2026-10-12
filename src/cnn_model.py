"""
A small 1D CNN over raw sEMG windows

Input: (batch, n_channels, window_samples) = (batch, 10, 20) for this
project's window size (PREPROCESSING.md: 20 samples / 200ms, chosen
previously and not revisited here, redoing the windowing after three days
of pipeline built around it would be a large, costly change for an
unproven benefit, and 200ms is itself a standard window length in
real-time myoelectric control literature).

The architecture is deliberately shallow: three conv blocks, two
max-pools. That is a direct constraint from the window size, not an
arbitrary choice. The temporal dimension is only 20 samples, so a
deeper stack of stride/kernel-2 poolings would run out of samples before
it ran out of layers (20 -> 10 -> 5 -> ... collapses fast; a fourth
pool would need to act on a length-2 or length-3 input).

Ends in adaptive average pooling to `pool_positions` positions (default
1, true global average pooling) rather than flattening the final
feature map whole into the classifier. `pool_positions = 1` was the previous
default and is a real trade-off made explicitly, not by default: it
discards whatever within-window timing information survives the two
max-pools (5 positions remain at window_samples = 20) in exchange for a
far smaller classifier (128 -> n_classes instead of up to 640 ->
n_classes). `pool_positions > 1` keeps more of that timing information,
`pool_positions = 5` is the fully-flattened case at this project's window
size, with no positions averaged away at all. `AdaptiveAvgPool1d` is
used instead of a hardcoded `Flatten`, specifically so this stays
well-defined even if `window_samples` ever changes (it always outputs
exactly `pool_positions` positions regardless of input length, where a
hardcoded `Flatten` after a fixed pooling stack would silently break);
`test_works_at_a_different_window_length` in `tests/test_cnn_model.py`
pins this down directly, including with `pool_positions > 1`. Choosing
`pool_positions` greater than however many positions the conv stack
actually leaves (5, at this project's window size) would average over a
tie-broken subset in an unhelpful way rather than error. The
constructor does not currently guard against this, since the training
script never passes a value that large; worth adding a check if this
class gets used somewhere that value isn't controlled by hand.
"""

from __future__ import annotations

import torch
import torch.nn as nn

class SEMGCNN(nn.Module):
    def __init__(self, n_channels: int, n_classes: int, *, dropout: float = 0.3, pool_positions: int = 1) -> None:
        super().__init__()
        if n_channels <= 0 or n_classes <= 0:
            raise ValueError(f"n_channels ({n_channels}) and n_classes ({n_classes}) must both be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        if pool_positions <= 0:
            raise ValueError(f"pool_positions must be positive, got {pool_positions}.")

        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size = 5, padding = 2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace = True),
            nn.Conv1d(32, 64, kernel_size = 3, padding = 1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace = True),
            nn.MaxPool1d(kernel_size = 2),  # window_samples = 20 -> 10
            nn.Conv1d(64, 128, kernel_size = 3, padding = 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace = True),
            nn.MaxPool1d(kernel_size = 2),  # 10 -> 5
            nn.AdaptiveAvgPool1d(pool_positions),  # see module docstring
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * pool_positions, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"Expected input of shape (batch, n_channels, window_samples), got {tuple(x.shape)}."
            )
        return self.classifier(self.features(x))

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)