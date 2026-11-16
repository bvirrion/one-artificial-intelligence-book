"""The chapter's pieces without training: the schedules, the prior test, the verdict, and
the general loop on a few steps of points."""
import sys
from pathlib import Path

import torch
from lab.denoisers import MLPDenoiser
from lab.diffusion import linear_schedule, prior_kl, zero_terminal_snr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_acceptance import LIMITS, verdict  # noqa: E402
from s02_shapes import draw, objective  # noqa: E402
from s05_planted import rescaled, with_terminal_snr  # noqa: E402
from s07_find import LIMIT, prior_test  # noqa: E402


def test_rescaled_schedule_matches_the_original_end():
    long, short = linear_schedule(1000), rescaled(100)
    assert abs(float(short.betas[-1]) - 0.2) < 1e-12 and abs(float(short.betas[1]) - 1e-3) < 1e-12
    assert float(short.alpha_bar[-1]) < 2 * float(long.alpha_bar[-1])
    assert float(linear_schedule(100).alpha_bar[-1]) > 0.3


def test_terminal_snr_is_set_and_step_one_kept():
    base = rescaled(100)
    for snr in (0.0, 1e-3, 0.01, 0.5):
        s = with_terminal_snr(base, snr)
        assert abs(float(s.snr()[-1]) - snr) < 1e-9 * max(1.0, snr)
        assert abs(float(s.alpha_bar[1] - base.alpha_bar[1])) < 1e-12
        assert bool((s.alpha_bar[1:].diff() < 0).all())
    zero = with_terminal_snr(base, 0.0)
    assert torch.allclose(zero.alpha_bar, zero_terminal_snr(base).alpha_bar, atol=1e-12)


def test_prior_test_flags_signal_left_at_the_end():
    x0 = torch.full((4, 1, 28, 28), -1.0)
    assert prior_test(rescaled(100), x0)[1]
    assert not prior_test(linear_schedule(100), x0)[1]
    kl = float(prior_kl(with_terminal_snr(rescaled(100), 0.01), x0.double()).mean())
    assert kl > LIMIT


def test_verdict_directions():
    good = {"end SNR": 0.0, "modes": 8, "brightness": 0.0, "classes": 0.0}
    assert verdict(good)[1]
    for k, (sign, limit) in LIMITS.items():
        bad = dict(good, **{k: limit * (1 + sign) + sign})
        line, passed = verdict(bad)
        assert not passed and f"{k} " in line and "FAIL" in line


def test_the_loop_runs_on_two_shapes():
    g = torch.Generator().manual_seed(0)
    s = rescaled(100)
    for shape in ((2,), (1, 4, 4)):
        dim = int(torch.tensor(shape).prod())
        model = MLPDenoiser(dim, width=16, depth=1)
        for kind in ("diffusion", "flow"):
            loss = objective(kind, s)(model, torch.randn(8, *shape, generator=g), None, g)
            assert loss.ndim == 0 and torch.isfinite(loss)
            x = draw(kind, model.eval(), s, torch.randn(5, *shape, generator=g), 3, chunk=2)
            assert x.shape == (5, *shape) and torch.isfinite(x).all()
