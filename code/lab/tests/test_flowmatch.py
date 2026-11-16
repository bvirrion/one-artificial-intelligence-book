"""lab.flowmatch against exact answers: for Gaussian data the best velocity on the straight
path is known in closed form, and the flow it defines is the affine map z -> MU + SIGMA z
(fast). Mutants show the checks can fail."""
import lab.flowmatch as FM
import pytest
import torch

MU, SIGMA = -1.0, 0.3


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def oracle(mu=MU, sigma=SIGMA):
    """E[noise - x0 | x_t] for x0 ~ N(mu, sigma^2), noise ~ N(0, 1), x_t = (1-t) x0 + t noise."""
    def velocity(x, t, cond=None):
        t = t.view(-1, *[1] * (x.ndim - 1)).to(x.dtype)
        var = (1 - t) ** 2 * sigma ** 2 + t ** 2
        r = x - (1 - t) * mu
        return t * r / var - (mu + (1 - t) * sigma ** 2 * r / var)
    return velocity


def test_the_path_starts_at_the_data_ends_at_the_noise_and_moves_at_constant_speed():
    x0, z = torch.randn(4, 3, generator=gen(1)), torch.randn(4, 3, generator=gen(2))
    assert torch.equal(FM.linear_path(x0, z, torch.zeros(4))[0], x0)
    assert torch.equal(FM.linear_path(x0, z, torch.ones(4))[0], z)
    a, v = FM.linear_path(x0, z, torch.full((4,), 0.3))
    b, _ = FM.linear_path(x0, z, torch.full((4,), 0.5))
    assert torch.allclose((b - a) / 0.2, v, atol=1e-5) and torch.equal(v, z - x0)


@pytest.mark.parametrize("method,steps,tol", [("euler", 400, 0.01), ("midpoint", 40, 0.002),
                                              ("heun", 40, 0.002), ("rk4", 20, 1e-4)])
def test_the_oracle_flow_is_the_affine_map(method, steps, tol):
    z = torch.randn(300, 2, generator=gen())
    x = FM.ode_sample(oracle(), z.shape, gen(), steps=steps, method=method, x_init=z)
    assert float((x - (MU + SIGMA * z)).abs().max()) < tol


def test_higher_order_methods_converge_faster():
    z = torch.randn(300, 2, generator=gen())
    err = {m: float((FM.ode_sample(oracle(), z.shape, gen(), steps=10, method=m, x_init=z)
                     - (MU + SIGMA * z)).abs().max()) for m in FM.METHODS}
    assert err["rk4"] < err["heun"] < err["euler"] and err["midpoint"] < err["euler"]


def test_mutant_integrating_the_wrong_way_is_caught():
    z = torch.randn(300, 2, generator=gen())
    x = FM.ode_sample(oracle(), z.shape, gen(), steps=20, method="rk4", x_init=z,
                      time_grid=torch.linspace(0, 1, 21))
    assert float((x - (MU + SIGMA * z)).abs().max()) > 0.1


def test_mutant_velocity_of_the_wrong_sign_is_caught():
    z = torch.randn(300, 2, generator=gen())
    flipped = lambda x, t, c=None: -oracle()(x, t)  # noqa: E731
    x = FM.ode_sample(flipped, z.shape, gen(), steps=20, method="rk4", x_init=z)
    assert float((x - (MU + SIGMA * z)).abs().max()) > 0.1


def test_data_to_noise_and_back_is_the_identity_with_the_oracle():
    x0 = MU + SIGMA * torch.randn(200, 3, generator=gen(4))
    z = FM.ode_sample(oracle(), x0.shape, gen(), steps=20, method="rk4", x_init=x0,
                      time_grid=torch.linspace(0, 1, 21))
    back = FM.ode_sample(oracle(), x0.shape, gen(), steps=20, method="rk4", x_init=z)
    assert torch.allclose(z, (x0 - MU) / SIGMA, atol=1e-3) and torch.allclose(back, x0, atol=1e-4)


def test_the_oracle_has_the_lowest_loss_and_the_loss_is_reproducible():
    x0 = MU + SIGMA * torch.randn(4000, 2, generator=gen())
    best = FM.fm_loss(oracle(), x0, gen(1))
    assert float(best) == float(FM.fm_loss(oracle(), x0, gen(1)))
    for wrong in (oracle(MU + 0.2), oracle(MU, 2 * SIGMA)):
        assert float(best) < float(FM.fm_loss(wrong, x0, gen(1)))


def test_the_loss_leaves_the_global_generator_alone_and_draws_t_then_noise():
    seen = []

    def model(x, t, cond=None):
        seen.append((x.clone(), t.clone()))
        return torch.zeros_like(x)
    x0 = torch.randn(8, 2)
    state = torch.random.get_rng_state()
    FM.fm_loss(model, x0, gen(3))
    assert torch.equal(torch.random.get_rng_state(), state)
    g = gen(3)
    t = torch.rand(8, generator=g)
    noise = torch.randn(8, 2, generator=g)
    assert torch.equal(seen[0][1], t)
    assert torch.allclose(seen[0][0], (1 - t[:, None]) * x0 + t[:, None] * noise)


def test_logit_normal_times_crowd_the_middle():
    u = FM.sample_t(20000, gen(), "uniform")
    ln = FM.sample_t(20000, gen(), "logit_normal")
    mid = lambda t: float(((t > 0.3) & (t < 0.7)).float().mean())  # noqa: E731
    assert abs(mid(u) - 0.4) < 0.02 and mid(ln) > 0.55 and abs(float(ln.mean()) - 0.5) < 0.01


def test_straightness_is_zero_for_a_point_mass_and_positive_for_a_spread():
    z = torch.randn(200, 2, generator=gen())
    point = FM.straightness(oracle(2.0, 0.0), z, steps=50)  # every path aims at one point
    spread = FM.straightness(oracle(0.0, 1.0), z, steps=50)  # noise to noise: v = (2t-1)x/var
    assert float(point.max()) < 1e-8 and float(spread.mean()) > 0.01


def test_reflow_pairs_are_where_the_flow_takes_the_noise():
    noise, x = FM.reflow_pairs(oracle(), (50, 2), gen(9), steps=20, method="rk4")
    assert torch.allclose(x, MU + SIGMA * noise, atol=1e-4)


def test_ot_coupling_is_a_permutation_that_shortens_the_pairs():
    x0 = torch.randn(64, 2, generator=gen(1)) + 3
    z = torch.randn(64, 2, generator=gen(2))
    zc = FM.ot_couple(x0, z)
    assert sorted(map(tuple, zc.tolist())) == sorted(map(tuple, z.tolist()))
    assert float(((x0 - zc) ** 2).sum()) < float(((x0 - z) ** 2).sum())


@pytest.mark.parametrize("shape", [(3, 2), (3, 1, 6, 5), (3, 2, 1, 4, 4), (3, 2, 7)])
def test_every_shape_goes_through(shape):
    m = lambda x, t, cond=None: torch.zeros_like(x)  # noqa: E731
    assert FM.fm_loss(m, torch.randn(shape), gen()).ndim == 0
    for method in FM.METHODS:
        assert FM.ode_sample(m, shape, gen(), steps=3, method=method).shape == shape
    assert FM.straightness(m, torch.randn(shape), steps=3).shape == (3,)
