"""The chapter's pieces on small inputs, without the cached runs: the lines, sorted W1 and its dual,
optimal matching, the penalties, spectral normalisation, the losses, modulation and truncation."""
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_lines import line, mlp  # noqa: E402
from s02_w1_1d import dual, w1_sorted  # noqa: E402
from s03_critic import clip, gradient_norms, turned, w1_exact  # noqa: E402
from s05_gp import gradient_penalty, penalty_without_graph  # noqa: E402
from s06_sn import normalised  # noqa: E402
from s07_r1 import r1_penalty  # noqa: E402
from s09_compare_ring import wgan_d, wgan_g  # noqa: E402
from s10_style import Modulation, StyleGenerator, discriminator  # noqa: E402
from s11_truncation import truncated  # noqa: E402


def gen(seed):
    return torch.Generator().manual_seed(seed)


def test_line_is_a_vertical_segment_at_theta():
    pts = line(0.3, 100, gen(0))
    assert torch.all(pts[:, 0] == 0.3) and 0 <= pts[:, 1].min() and pts[:, 1].max() <= 1


def test_sorted_w1_and_dual_on_a_shift():
    x = torch.randn(1000, generator=gen(1))
    assert math.isclose(w1_sorted(x, x + 0.5), 0.5, abs_tol=1e-6)
    assert math.isclose(dual(lambda t: t, x, x + 0.5), 0.5, abs_tol=1e-6)
    assert dual(torch.tanh, x, x + 0.5) < 0.5


def test_matching_of_a_set_with_itself_turned_is_the_chord():
    assert w1_exact(n=50) > 0
    x = turned(10, gen(2))
    assert x.shape == (10, 2) and abs(x.norm(dim=1).mean() - 2) < 0.2


def test_gradient_norm_of_a_linear_critic_is_its_weight_norm():
    f = nn.Linear(2, 1)
    with torch.no_grad():
        f.weight.copy_(torch.tensor([[3.0, 4.0]]))
    x, y = torch.randn(8, 2, generator=gen(3)), torch.randn(8, 2, generator=gen(4))
    assert torch.allclose(gradient_norms(f, x, y, gen(5)), torch.full((8,), 5.0))
    assert math.isclose(gradient_penalty(f, x, y, gen(5)).item(), 10 * 16, rel_tol=1e-5)
    assert math.isclose(r1_penalty(f, x, 0.2).item(), 0.1 * 25, rel_tol=1e-5)


def test_penalty_with_graph_reaches_the_weights_and_without_does_not():
    f = mlp(seed=0)
    x, y = torch.randn(16, 2, generator=gen(6)), torch.randn(16, 2, generator=gen(7))
    gradient_penalty(f, x, y, gen(8)).backward()
    assert f[0].weight.grad.abs().sum() > 0
    f.zero_grad()
    assert not penalty_without_graph(f, x, y, gen(8)).requires_grad


def test_clipping_and_spectral_normalisation_bound_the_weights():
    f = mlp(seed=1)
    clip(0.01)(f)
    assert all(p.abs().max() <= 0.01 for p in f.parameters())
    g = normalised(seed=2)
    x = torch.randn(4, 2, generator=gen(9))
    for _ in range(30):
        g(x)
    g.eval()
    with torch.no_grad():
        tops = [torch.linalg.matrix_norm(g[i].weight, ord=2).item() for i in (0, 2, 4)]
    assert all(abs(t - 1) < 0.05 for t in tops)


def test_wasserstein_losses_have_opposite_signs():
    D = nn.Linear(2, 1)
    real, fake = torch.ones(4, 2), torch.zeros(4, 2)
    assert math.isclose(wgan_d()(D, real, fake, gen(0)).item(),
                        -(D(real).mean() - D(fake).mean()).item(), rel_tol=1e-6)
    assert math.isclose(wgan_g(D, fake).item(), -D(fake).mean().item(), rel_tol=1e-6)


def test_modulation_sets_each_channel_mean_and_scale_from_the_style():
    m = Modulation(3)
    with torch.no_grad():
        m.affine.weight.zero_()
        m.affine.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 2.0, -1.0, 0.5]))
    out = m(torch.randn(2, 3, 7, 7, generator=gen(10)), torch.zeros(2, 64))
    assert torch.allclose(out.mean((2, 3)), torch.tensor([[2.0, -1.0, 0.5]] * 2), atol=1e-5)
    assert torch.allclose(out.std((2, 3), unbiased=False), torch.tensor([[2.0, 1.0, 1.0]] * 2),
                          atol=1e-3)


def test_style_generator_shapes_and_truncation_to_the_mean():
    G = StyleGenerator().eval()
    z = torch.randn(3, 64, generator=gen(11))
    x = G(z)
    assert x.shape == (3, 1, 28, 28) and x.min() >= 0 and x.max() <= 1
    w_avg = torch.zeros(64)
    with torch.no_grad():
        same = truncated(G, w_avg, z, 0.0)
        assert torch.allclose(same[0], same[1]) and torch.allclose(truncated(G, w_avg, z, 1.0), x)
    assert discriminator()(x).shape == (3, 1)
