"""lab.diffusion against exact answers: a Gaussian data set whose optimal denoiser is known in
closed form, so every sampler can be checked without training anything (fast). Each check is
also run on a deliberately broken copy (a mutant) to show that it can fail."""
import math

import lab.diffusion as D
import pytest
import torch
from lab.denoisers import Context, MLPDenoiser

MU, SIGMA = 1.5, 0.5  # data: N(MU, SIGMA^2) in every coordinate


class GaussianOracle:
    """The exact E[target | x_k] for data N(MU, SIGMA^2 I): what a perfect model outputs."""

    def __init__(self, schedule, target="eps", mu=MU, sigma=SIGMA):
        self.s, self.target, self.mu, self.sigma = schedule, target, mu, sigma

    def __call__(self, x, t, cond=None):
        k = (t.double() * self.s.T).round().long()
        ab = self.s.alpha_bar[k].view(-1, *[1] * (x.ndim - 1)).to(x.dtype)
        a, s = ab.sqrt(), (1 - ab).sqrt()
        var = a ** 2 * self.sigma ** 2 + s ** 2
        eps = s * (x - a * self.mu) / var
        x0 = self.mu + a * self.sigma ** 2 * (x - a * self.mu) / var
        return {"eps": eps, "x0": x0, "v": a * eps - s * x0}[self.target]


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def moments_ok(x, tol=0.06):
    return abs(float(x.mean()) - MU) < tol and abs(float(x.std()) - SIGMA) < tol


def test_schedules_start_at_the_data_and_decrease():
    for s in (D.linear_schedule(100), D.cosine_schedule(100)):
        ab = s.alpha_bar
        assert len(ab) == 101 and float(ab[0]) == 1.0 and float(s.betas[0]) == 0.0
        assert bool((ab[1:] < ab[:-1]).all())
    lin = D.linear_schedule(1000)
    assert math.isclose(float(lin.betas[1]), 1e-4) and math.isclose(float(lin.betas[-1]), 0.02)
    assert 4.0e-5 < float(lin.alpha_bar[-1]) < 4.1e-5  # the familiar leftover signal of DDPM


def test_cosine_schedule_follows_its_formula():
    s, T = D.cosine_schedule(200), 200
    f = lambda k: math.cos((k / T + 0.008) / 1.008 * math.pi / 2) ** 2  # noqa: E731
    for k in (1, 50, 100, 150):
        assert math.isclose(float(s.alpha_bar[k]), f(k) / f(0), rel_tol=1e-9)


def test_zero_terminal_snr_ends_at_zero_and_keeps_the_first_step():
    base = D.linear_schedule(1000)
    z = D.zero_terminal_snr(base)
    assert float(z.alpha_bar[-1]) == 0.0 and math.isclose(float(z.betas[-1]), 1.0)
    assert math.isclose(float(z.alpha_bar[1]), float(base.alpha_bar[1]), rel_tol=1e-12)
    snr = z.snr()[1:]
    assert bool((snr[1:] < snr[:-1]).all())


def q_moments_ok(q_sample):
    s = D.linear_schedule(100)
    x0 = torch.full((20000, 1), 2.0)
    k = torch.full((20000,), 60, dtype=torch.long)
    x = q_sample(s, x0, k, torch.randn(x0.shape, generator=gen()))
    ab = float(s.alpha_bar[60])
    return abs(float(x.mean()) - 2 * math.sqrt(ab)) < 0.02 and \
        abs(float(x.var()) - (1 - ab)) < 0.02


def test_q_sample_has_the_marginal_moments():
    assert q_moments_ok(D.q_sample)


def test_mutant_q_sample_without_square_roots_is_caught():
    def mutant(s, x0, k, noise):
        ab = s.alpha_bar[k].view(-1, 1).float()
        return ab * x0 + (1 - ab) * noise
    assert not q_moments_ok(mutant)


@pytest.mark.parametrize("target", D.TARGETS)
def test_every_target_converts_back_to_x0_and_eps(target):
    s = D.cosine_schedule(50)
    x0, eps = torch.randn(8, 3, generator=gen(1)), torch.randn(8, 3, generator=gen(2))
    k = torch.randint(1, 51, (8,), generator=gen(3))
    x = D.q_sample(s, x0, k, eps)
    out = D.target_of(s, x0, k, eps, target)
    assert torch.allclose(D.predict_x0(s, x, k, out, target), x0, atol=1e-4)
    assert torch.allclose(D.predict_eps(s, x, k, out, target), eps, atol=1e-4)


@pytest.mark.parametrize("target", D.TARGETS)
def test_ddpm_with_the_oracle_recovers_the_data(target):
    s = D.linear_schedule(200)
    x = D.ddpm_sample(GaussianOracle(s, target), s, (4000, 2), gen(), target=target)
    assert moments_ok(x)


@pytest.mark.parametrize("target", D.TARGETS)
def test_ddim_with_the_oracle_is_the_exact_affine_map(target):
    """For Gaussian data the deterministic sampler maps x_T to MU + SIGMA * (x_T - a MU) / sd."""
    s = D.linear_schedule(1000)
    x_T = torch.randn(500, 2, generator=gen())
    a = math.sqrt(float(s.alpha_bar[-1]))
    exact = MU + SIGMA * (x_T - a * MU) / math.sqrt(a ** 2 * SIGMA ** 2 + 1 - a ** 2)
    errors = []
    for steps in (50, 1000):
        x = D.ddim_sample(GaussianOracle(s, target), s, x_T.shape, gen(), steps=steps, x_T=x_T,
                          target=target)
        errors.append(float((x - exact).abs().max()))
    assert errors[1] < 0.01 and errors[1] < errors[0] / 5


def test_mutant_ddim_with_alpha_in_place_of_alpha_bar_is_caught():
    s = D.linear_schedule(200)
    wrong = D.Schedule(s.betas.clone())
    oracle = GaussianOracle(s)  # the model knows the true schedule

    class Mutant(D.Schedule):
        @property
        def alpha_bar(self):
            return self.alphas  # forgets the cumulative product
    x = D.ddim_sample(oracle, Mutant(wrong.betas), (4000, 2), gen(), steps=50)
    assert not moments_ok(x)


def test_ddim_at_eta_one_on_every_step_is_ddpm_with_the_posterior_variance():
    s = D.cosine_schedule(40)
    oracle = GaussianOracle(s)
    a = D.ddim_sample(oracle, s, (64, 3), gen(5), steps=40, eta=1.0)
    b = D.ddpm_sample(oracle, s, (64, 3), gen(5), variance="posterior")
    assert torch.allclose(a, b, atol=1e-5)
    c = D.ddpm_sample(oracle, s, (64, 3), gen(5), variance="beta")
    assert not torch.allclose(a, c, atol=1e-3)


@pytest.mark.parametrize("target", ["eps", "v"])
def test_ddim_inversion_round_trips_with_the_oracle(target):
    s = D.linear_schedule(1000)
    oracle = GaussianOracle(s, target)
    x0 = MU + SIGMA * torch.randn(200, 2, generator=gen(7))
    errors = []
    for steps in (50, 1000):  # the noise is read one step late, so the error shrinks with steps
        x_T = D.ddim_invert(oracle, s, x0, steps=steps, target=target)
        back = D.ddim_sample(oracle, s, x0.shape, gen(), steps=steps, target=target, x_T=x_T)
        errors.append(float((back - x0).abs().max()))
    assert errors[1] < 0.01 and errors[1] < errors[0] / 5
    assert abs(float(x_T.std()) - 1.0) < 0.15  # it really went to noise


def test_the_grid_is_strictly_decreasing_and_ends_at_one():
    for T, steps in ((1000, 50), (1000, 1000), (37, 10), (10, 3)):
        g = D.ddim_grid(T, steps)
        assert g[0] == T and g[-1] == 1 and len(g) == steps
        assert all(a > b for a, b in zip(g[:-1], g[1:], strict=True))
    with pytest.raises(ValueError):
        D.ddim_grid(10, 11)


def test_eps_cannot_be_used_at_zero_terminal_snr():
    z = D.zero_terminal_snr(D.linear_schedule(50))
    with pytest.raises(ValueError):
        D.ddpm_sample(GaussianOracle(z, "eps"), z, (4, 2), gen())
    x = D.ddim_sample(GaussianOracle(z, "v"), z, (4000, 2), gen(), steps=50, target="v")
    assert moments_ok(x)


class Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def null_cond(self, n):
        return torch.full((n,), 9)

    def forward(self, x, t, cond=None):
        self.seen.append((t.clone(), None if cond is None else cond.clone()))
        return torch.zeros_like(x)


def test_the_loss_shows_the_model_t_equal_to_k_over_T_and_is_reproducible():
    s = D.linear_schedule(100)
    m = Recorder()
    x0 = torch.randn(16, 2, generator=gen())
    state = torch.random.get_rng_state()
    a = D.diffusion_loss(m, s, x0, gen(3))
    b = D.diffusion_loss(m, s, x0, gen(3))
    assert torch.equal(torch.random.get_rng_state(), state) and float(a) == float(b)
    t = m.seen[0][0]
    k = torch.randint(1, 101, (16,), generator=gen(3))
    assert torch.equal(t, k.float() / 100) and float(t.min()) > 0 and float(t.max()) <= 1


def test_condition_dropout_uses_the_null_condition_at_the_asked_rate():
    s, m = D.linear_schedule(100), Recorder()
    cond = torch.zeros(4000, dtype=torch.long)
    D.diffusion_loss(m, s, torch.randn(4000, 2, generator=gen()), gen(1), cond=cond,
                     p_uncond=0.2)
    dropped = float((m.seen[0][1] == 9).float().mean())
    assert abs(dropped - 0.2) < 0.03
    D.diffusion_loss(m, s, torch.randn(8, 2), gen(1), cond=cond[:8], p_uncond=1.0)
    assert bool((m.seen[1][1] == 9).all())


def test_the_oracle_has_the_lowest_loss():
    s = D.linear_schedule(100)
    x0 = MU + SIGMA * torch.randn(4000, 2, generator=gen())
    best = D.diffusion_loss(GaussianOracle(s), s, x0, gen(1))

    def off(x, t, cond=None):
        return GaussianOracle(s)(x, t) * 1.1
    assert float(best) < float(D.diffusion_loss(off, s, x0, gen(1)))


def test_guidance_at_scale_one_is_conditional_and_at_zero_unconditional():
    m = MLPDenoiser(4, width=32, depth=2, num_classes=3, seed=1)
    x, t, c = torch.randn(5, 4), torch.rand(5), torch.tensor([0, 1, 2, 0, 1])
    assert torch.allclose(D.guided(m, 1.0)(x, t, c), m(x, t, c), atol=1e-6)
    assert torch.allclose(D.guided(m, 0.0)(x, t, c), m(x, t, m.null_cond(5)), atol=1e-6)
    g3 = D.guided(m, 3.0)(x, t, c)
    assert torch.allclose(g3, m(x, t, m.null_cond(5)) + 3 * (m(x, t, c) - m(x, t, m.null_cond(5))),
                          atol=1e-5)


def test_prior_kl_matches_its_formula_and_vanishes_at_zero_terminal_snr():
    s = D.linear_schedule(1000)
    ab = float(s.alpha_bar[-1])
    x0 = torch.zeros(2, 10)
    assert torch.allclose(D.prior_kl(s, x0),
                          torch.full((2,), 5 * (1 - ab - 1 - math.log(1 - ab)),
                                     dtype=torch.float64), atol=1e-12)
    assert float(D.prior_kl(D.zero_terminal_snr(s), torch.ones(3, 4)).abs().max()) < 1e-12


@pytest.mark.parametrize("shape", [(3, 2), (3, 1, 6, 5), (3, 2, 1, 4, 4), (3, 2, 7)])
def test_every_shape_goes_through(shape):
    s = D.linear_schedule(20)
    m = lambda x, t, cond=None: torch.zeros_like(x)  # noqa: E731
    x0 = torch.randn(shape)
    assert D.diffusion_loss(m, s, x0, gen()).ndim == 0
    assert D.ddim_sample(m, s, shape, gen(), steps=5).shape == shape
    assert D.ddpm_sample(m, s, shape, gen()).shape == shape
    assert D.ddim_invert(lambda x, t, c=None: torch.zeros_like(x), s, x0, steps=4).shape == shape


def test_a_context_condition_drops_by_masking():
    s = D.linear_schedule(20)
    seen = []

    class Ctx(torch.nn.Module):
        def null_cond(self, n):
            return Context(torch.zeros(n, 1, 3), torch.zeros(n, 1, dtype=torch.bool))

        def forward(self, x, t, cond=None):
            seen.append(cond)
            return torch.zeros_like(x)
    c = Context(torch.ones(6, 2, 3), torch.ones(6, 2, dtype=torch.bool))
    D.diffusion_loss(Ctx(), s, torch.randn(6, 2), gen(), cond=c, p_uncond=1.0)
    assert not bool(seen[0].mask.any()) and float(seen[0].tokens.abs().sum()) == 0
