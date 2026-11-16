"""The chapter's pieces without training: the small U-Net's shapes and switches, the patch
round trip and its planted bug, and adaLN-Zero's identity start."""
import sys
from pathlib import Path

import torch
from lab.denoisers import DiT, patchify

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from lab.denoisers import unpatchify  # noqa: E402
from s02_down_up import TinyUNet  # noqa: E402
from s06_patches import round_trip, unpatchify_wrong  # noqa: E402


def test_tiny_unet_keeps_the_shape_in_every_variant():
    x, t = torch.randn(3, 1, 28, 28), torch.rand(3)
    for kw in ({}, {"skips": False}, {"time": "channel"}):
        assert TinyUNet(**kw)(x, t).shape == x.shape
    with_skips, without = (sum(p.numel() for p in TinyUNet(skips=s).parameters())
                           for s in (True, False))
    assert with_skips - without == 11520


def test_time_reaches_the_output():
    torch.manual_seed(0)
    x = torch.randn(2, 1, 28, 28)
    for kw in ({}, {"time": "channel"}):
        model = TinyUNet(**kw)
        a, b = model(x, torch.full((2,), 0.1)), model(x, torch.full((2,), 0.9))
        assert (a - b).abs().max() > 1e-4


def test_round_trip_catches_the_shuffle_only_with_channels():
    g = torch.Generator().manual_seed(0)
    one, three = torch.rand(2, 1, 28, 28, generator=g), torch.rand(2, 3, 28, 20, generator=g)
    assert round_trip(unpatchify, three, 4) == 0 and round_trip(unpatchify_wrong, one, 4) == 0
    assert round_trip(unpatchify_wrong, three, 4) > 0.5
    assert patchify(one, 4).shape == (2, 49, 16) and patchify(one, 7).shape == (2, 16, 49)


def test_adaln_zero_starts_as_the_identity():
    x, t = torch.randn(4, 1, 28, 28), torch.rand(4)
    for zero in (True, False):
        model = DiT(1, 28, patch=4, d=32, heads=2, layers=2, ada_zero=zero)
        h = model.patch_in(patchify(x, 4)) + model.pos
        change = (model.blocks[0](h, model.embed(t)) - h).abs().max()
        assert (change == 0) == zero
        assert model(x, t).abs().max() == 0
