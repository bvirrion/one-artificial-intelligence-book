"""lab.toy2d: the mixtures' exact scores and oracles, checked against autograd, against the
samplers of lab.diffusion and lab.flowmatch, and against mutants (fast)."""
import math

import lab.diffusion as D
import lab.flowmatch as FM
import lab.toy2d as T2
import pytest
import torch


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("name", T2.NAMES)
def test_the_score_is_the_gradient_of_the_log_density(name):
    mix = T2.mixture(name)
    x = (2 * torch.randn(50, 2, generator=gen(), dtype=torch.float64)).requires_grad_()
    (g,) = torch.autograd.grad(mix.log_density(x).sum(), x)
    assert torch.allclose(mix.score(x.detach()), g, atol=1e-8)


@pytest.mark.parametrize("name", T2.NAMES)
def test_the_density_integrates_to_one(name):
    xs, _, dens = T2.density_grid(T2.mixture(name), lim=4.0, n=400)
    h = float(xs[1] - xs[0])
    assert abs(float(dens.sum()) * h * h - 1.0) < 0.01


def test_sampling_is_reproducible_and_follows_the_weights():
    mix = T2.mixture("two_modes")
    a, b = mix.sample(20000, gen(1)), mix.sample(20000, gen(1))
    assert torch.equal(a, b)
    assert abs(float((a[:, 0] < 0).float().mean()) - 0.8) < 0.01
    x, idx = mix.sample_labelled(10, gen(1))
    assert torch.equal(x, mix.sample(10, gen(1))) and idx.shape == (10,)


def test_a_scaled_mixture_is_the_law_of_a_x_plus_s_z():
    mix = T2.mixture("ring8")
    x = mix.sample(40000, gen(2))
    y = 0.6 * x + 0.8 * torch.randn(x.shape, generator=gen(3))
    m = mix.scaled(0.6, 0.8)
    assert abs(float(y.var(0).mean()) - float((m.stds ** 2).mean() + (m.means ** 2).mean(0).sum() / 2
                                           - ((m.weights[:, None] * m.means).sum(0) ** 2).mean())) < 0.02
    # the average log density of samples is the negative entropy: compare with a sample of m itself
    own = m.sample(40000, gen(4))
    assert abs(float(m.log_density(y).mean()) - float(m.log_density(own).mean())) < 0.02


@pytest.mark.parametrize("target", D.TARGETS)
def test_ddim_with_the_diffusion_oracle_finds_every_mode(target):
    mix, s = T2.mixture("ring8"), D.cosine_schedule(200)
    x = D.ddim_sample(T2.diffusion_oracle(mix, s, target), s, (2000, 2), gen(), steps=100,
                      target=target)
    cov = T2.modes_covered(x, mix)
    assert cov["modes"] == 8 and cov["quality"] > 0.95


def test_ddpm_with_the_oracle_keeps_the_mode_weights():
    mix, s = T2.mixture("two_modes"), D.cosine_schedule(200)  # linear at T=200 leaves signal
    x = D.ddpm_sample(T2.diffusion_oracle(mix, s), s, (4000, 2), gen())
    assert abs(float((x[:, 0] < 0).float().mean()) - 0.8) < 0.03


def test_mutant_oracle_without_the_signal_scaling_is_caught():
    mix, s = T2.mixture("ring8"), D.cosine_schedule(200)

    def mutant(x, t, cond=None):
        k = (t.double() * s.T).round().long()
        sd = (1 - s.alpha_bar[k]).sqrt().view(-1, 1).float()
        return -sd * T2.Mixture(mix.weights, mix.means, mix.stds).convolved(1.0).score(x)
    x = D.ddim_sample(mutant, s, (2000, 2), gen(), steps=100)
    assert T2.modes_covered(x, mix)["quality"] < 0.5


@pytest.mark.parametrize("name", ["ring8", "grid25"])
def test_the_flow_with_the_velocity_oracle_finds_every_mode(name):
    mix = T2.mixture(name)
    x = FM.ode_sample(T2.velocity_oracle(mix), (3000, 2), gen(), steps=100, method="euler")
    cov = T2.modes_covered(x, mix)
    assert cov["modes"] == mix.K and cov["quality"] > 0.9


def test_the_velocity_oracle_has_the_lowest_flow_loss():
    mix = T2.mixture("moons")
    x0 = mix.sample(4000, gen())
    v = T2.velocity_oracle(mix)
    # one t per row costs a call each: share a few times instead
    t = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9]).repeat(800)
    best = FM.fm_loss(v, x0, gen(1), t=t)
    worse = FM.fm_loss(lambda x, tt, c=None: 1.1 * v(x, tt), x0, gen(1), t=t)
    assert float(best) < float(worse)


def test_the_velocity_oracle_at_the_ends():
    mix = T2.mixture("gaussian")
    x = torch.randn(5, 2, generator=gen())
    mean = (mix.weights[:, None] * mix.means).sum(0).float()
    assert torch.allclose(T2.velocity_oracle(mix)(x, torch.ones(5)), x - mean, atol=1e-6)
    assert torch.allclose(T2.velocity_oracle(mix)(x, torch.zeros(5)), -x, atol=1e-6)


def test_the_gaussian_oracle_matches_the_closed_form():
    mix, s = T2.mixture("gaussian"), D.linear_schedule(100)
    x, k = torch.randn(6, 2, generator=gen()), 40
    t = torch.full((6,), k / 100)
    ab = float(s.alpha_bar[k])
    a, sd = math.sqrt(ab), math.sqrt(1 - ab)
    mu, sig = mix.means[0].float(), float(mix.stds[0])
    eps = sd * (x - a * mu) / (a ** 2 * sig ** 2 + sd ** 2)
    assert torch.allclose(T2.diffusion_oracle(mix, s)(x, t), eps, atol=1e-5)


def test_modes_covered_counts_a_collapsed_sampler_as_one_mode():
    mix = T2.mixture("ring8")
    collapsed = mix.means[0].float() + 0.05 * torch.randn(500, 2, generator=gen())
    cov = T2.modes_covered(collapsed, mix)
    assert cov["modes"] == 1 and cov["quality"] > 0.99
    spread = 3 * torch.randn(500, 2, generator=gen())
    assert T2.modes_covered(spread, mix)["quality"] < 0.2
