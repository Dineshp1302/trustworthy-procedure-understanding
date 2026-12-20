"""Baseline models for step segmentation. Input (B, T, D) -> logits (B, T, C).

- FrameMLP: looks at each frame on its own (no sense of time). Shows how much
  a single hand pose reveals about the current step.
- BiGRU: reads the whole sequence forwards and backwards, so each frame's
  prediction can use what happens before and after it.
"""
from __future__ import annotations

import torch
from torch import nn


class FrameMLP(nn.Module):
    def __init__(self, d_in: int, n_classes: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x)


class BiGRU(nn.Module):
    def __init__(self, d_in: int, n_classes: int, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h = self.inp(x)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.gru(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        else:
            h, _ = self.gru(h)
        return self.out(h)


MODELS = {"mlp": FrameMLP, "gru": BiGRU}
