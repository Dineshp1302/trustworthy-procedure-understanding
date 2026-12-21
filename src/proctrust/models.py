"""Step segmentation models. Input (B, T, D) -> logits (B, T, C).

- FrameMLP: looks at each frame on its own (no sense of time). Shows how much
  a single hand pose reveals about the current step.
- BiGRU: reads the whole sequence forwards and backwards, so each frame's
  prediction can use what happens before and after it.
- MSTCN: dilated temporal convolutions in several refining stages, trained
  with a smoothing loss against over-segmentation.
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


def length_mask(lengths: torch.Tensor | None, B: int, T: int, device) -> torch.Tensor:
    """(B, 1, T) float mask: 1 for real frames, 0 for padding."""
    if lengths is None:
        return torch.ones(B, 1, T, device=device)
    ar = torch.arange(T, device=device)[None, :]
    return (ar < lengths.to(device)[:, None]).float()[:, None, :]


class DilatedResidual(nn.Module):
    def __init__(self, dilation: int, channels: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.proj = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.proj(torch.relu(self.conv(x))))
        return (x + out) * mask


class SingleStage(nn.Module):
    def __init__(self, layers: int, channels: int, d_in: int, n_classes: int, dropout: float):
        super().__init__()
        self.inp = nn.Conv1d(d_in, channels, 1)
        self.layers = nn.ModuleList(DilatedResidual(2 ** i, channels, dropout)
                                    for i in range(layers))
        self.out = nn.Conv1d(channels, n_classes, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) * mask
        for layer in self.layers:
            h = layer(h, mask)
        return self.out(h) * mask


class MSTCN(nn.Module):
    """Multi-stage temporal convolutional network (Farha & Gall, CVPR 2019).

    Stage 1 maps features to class scores with dilated convolutions
    (dilation 1, 2, 4, ..., so 10 layers see ~2,000 frames). Each later stage
    takes the previous stage's class probabilities and refines them, which
    tends to remove short, spurious segments.
    """

    def __init__(self, d_in: int, n_classes: int, hidden: int = 64, stages: int = 4,
                 layers: int = 10, dropout: float = 0.3):
        super().__init__()
        self.stages = nn.ModuleList(
            [SingleStage(layers, hidden, d_in, n_classes, dropout)] +
            [SingleStage(layers, hidden, n_classes, n_classes, dropout)
             for _ in range(stages - 1)])

    def forward_stages(self, x: torch.Tensor, lengths: torch.Tensor | None = None
                       ) -> list[torch.Tensor]:
        """All stage outputs, each (B, T, C)."""
        mask = length_mask(lengths, x.shape[0], x.shape[1], x.device)
        h = x.transpose(1, 2)                      # (B, D, T)
        outs = []
        for i, stage in enumerate(self.stages):
            h = stage(h if i == 0 else torch.softmax(h, dim=1) * mask, mask)
            outs.append(h.transpose(1, 2))
        return outs

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_stages(x, lengths)[-1]


def smoothing_loss(logits: torch.Tensor, lengths: torch.Tensor | None,
                   tau: float = 4.0) -> torch.Tensor:
    """Truncated MSE between log-probabilities of neighbouring frames.

    Penalises predictions that jump between classes from one frame to the
    next (over-segmentation). Differences above tau are clipped, so real
    step changes are not punished too hard.
    """
    lp = torch.log_softmax(logits, dim=-1)
    diff = (lp[:, 1:] - lp[:, :-1].detach()) ** 2
    diff = diff.clamp(max=tau ** 2).mean(dim=-1)            # (B, T-1)
    mask = length_mask(lengths, logits.shape[0], logits.shape[1], logits.device)[:, 0, 1:]
    return (diff * mask).sum() / mask.sum().clamp(min=1)


MODELS = {"mlp": FrameMLP, "gru": BiGRU, "mstcn": MSTCN}
