import torch

from proctrust.models import MSTCN, smoothing_loss


def test_mstcn_shapes():
    m = MSTCN(d_in=140, n_classes=11, hidden=16, stages=3, layers=4).eval()
    x = torch.randn(2, 50, 140)
    outs = m.forward_stages(x)
    assert len(outs) == 3 and all(o.shape == (2, 50, 11) for o in outs)
    assert m(x).shape == (2, 50, 11)


def test_padding_does_not_change_predictions():
    torch.manual_seed(0)
    m = MSTCN(d_in=8, n_classes=5, hidden=16, stages=2, layers=4).eval()
    short = torch.randn(1, 30, 8)
    padded = torch.cat([short, torch.randn(1, 20, 8) * 100], dim=1)   # junk padding
    batch = torch.cat([padded, torch.randn(1, 50, 8)], dim=0)
    out_alone = m(short, torch.tensor([30]))
    out_batch = m(batch, torch.tensor([30, 50]))
    assert torch.allclose(out_alone[0], out_batch[0, :30], atol=1e-5)


def test_smoothing_loss_zero_for_constant_and_positive_for_flicker():
    steady = torch.zeros(1, 10, 3)
    steady[..., 0] = 5.0
    assert smoothing_loss(steady, None).item() == 0.0
    flicker = steady.clone()
    flicker[0, ::2, 0], flicker[0, ::2, 1] = 0.0, 5.0
    assert smoothing_loss(flicker, None).item() > 0.0


def test_smoothing_loss_ignores_padding():
    x = torch.zeros(1, 10, 3)
    x[0, 6:, 1] = 50.0            # big jump only inside the padding
    assert smoothing_loss(x, torch.tensor([5])).item() == 0.0
