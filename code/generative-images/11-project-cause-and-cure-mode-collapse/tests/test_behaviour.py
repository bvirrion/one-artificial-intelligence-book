"""The chapter's pieces on small inputs: the acceptance test, the audit on planted models, the
fixes' building blocks, a few training steps, and the image audits with a stand-in classifier."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_acceptance import GRID, audit, passes  # noqa: E402
from s02_audit import collapsed, veegan_modes  # noqa: E402
from s03_collapse import Z, d_nonsat, g_nonsat, mlp, train  # noqa: E402
from s05_fixes import MinibatchStd, gp_loss, r1_loss, sn_mlp, unrolled  # noqa: E402
from s08_images import class_audit  # noqa: E402
from s09_hidden import spread  # noqa: E402


def test_acceptance_needs_every_seed_and_both_thresholds():
    good = [(25, 0.95)] * 5
    assert passes(good)
    assert not passes(good[:4])
    assert not passes(good[:4] + [(22, 0.95)])
    assert not passes(good[:4] + [(25, 0.89)])


def test_audit_passes_data_and_catches_planted_failures():
    g = torch.Generator().manual_seed(0)
    modes, quality = audit(GRID.sample(2500, g))
    assert modes == 25 and quality > 0.97
    x = collapsed(2500, g)
    assert audit(x)[0] == 6 and veegan_modes(x) > 6
    assert audit(GRID.sample(2500, g) + 0.1 * torch.randn(2500, 2, generator=g))[1] < 0.7


def test_minibatch_std_adds_one_constant_feature():
    h = torch.randn(16, 5, generator=torch.Generator().manual_seed(1))
    out = MinibatchStd()(h)
    assert out.shape == (16, 6) and torch.equal(out[:, :5], h)
    assert torch.allclose(out[:, 5], h.std(0).mean().expand(16))
    D = mlp(2, 8, 1, 0, extra=MinibatchStd())
    assert D(torch.zeros(4, 2)).shape == (4, 1)


def test_unrolled_with_no_steps_is_the_plain_loss():
    D, g = mlp(2, 8, 1, 0), torch.Generator().manual_seed(2)
    fake, real = torch.randn(32, 2, generator=g), torch.randn(32, 2, generator=g)
    assert torch.allclose(unrolled(k=0)(D, fake, real), g_nonsat(D, fake, real))
    assert unrolled(k=2)(D, fake.requires_grad_(True), real).requires_grad


def test_penalties_add_to_the_losses():
    D, g = mlp(2, 8, 1, 0), torch.Generator().manual_seed(3)
    real, fake = torch.randn(32, 2, generator=g), torch.randn(32, 2, generator=g)
    assert r1_loss(D, real.clone(), fake, g, gamma=1.0) > d_nonsat(D, real, fake, g)
    assert torch.isfinite(gp_loss(D, real, fake, g))
    assert sn_mlp(0)(real).shape == (32, 1)


def test_a_short_run_returns_a_generator_of_points():
    G = train(0, steps=20, n=32)
    with torch.no_grad():
        assert G(torch.randn(10, Z)).shape == (10, 2)


class Fake:
    """A stand-in classifier: class = first feature's bin, features = the input itself."""

    def probs(self, x):
        cls = (x[:, 0] * 10).clamp(0, 9).long()
        return torch.nn.functional.one_hot(cls, 10).float()

    def embed(self, x):
        return x


def test_class_audit_and_spread_on_a_stand_in():
    g = torch.Generator().manual_seed(4)
    x = torch.rand(1000, 3, generator=g)
    classes, share, counts = class_audit(x, Fake())
    assert classes == 10 and share == 1.0 and counts.sum() == 1000
    same = x[:1].repeat(1000, 1)
    assert class_audit(same, Fake())[0] == 1
    s = spread(same, Fake(), x, Fake().probs(x).argmax(1))
    assert [v for v in s if v is not None] == [0.0]
