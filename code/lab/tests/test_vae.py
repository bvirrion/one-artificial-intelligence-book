"""lab.vae against exact answers: the Gaussian KL, the two likelihoods, free bits, and the
importance-weighted bound on a linear Gaussian model whose log-likelihood is known (fast)."""
import math

import lab.vae as V
import pytest
import torch

pytestmark = pytest.mark.filterwarnings("ignore:Converting a tensor with requires_grad")


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_the_kl_matches_a_monte_carlo_estimate():
    mean, logvar = torch.tensor([0.7]), torch.tensor([-0.6])
    z = V.reparameterise(mean.expand(200000), logvar.expand(200000), gen())
    log_q = -0.5 * (math.log(2 * math.pi) + logvar + (z - mean) ** 2 / logvar.exp())
    log_p = -0.5 * (math.log(2 * math.pi) + z ** 2)
    assert abs(float((log_q - log_p).mean()) - float(V.gaussian_kl(mean, logvar))) < 0.01


def test_reparameterisation_uses_the_generator_and_the_half_log_variance():
    mean, logvar = torch.zeros(5), torch.full((5,), math.log(4.0))
    z = V.reparameterise(mean, logvar, gen(3))
    assert torch.allclose(z, 2.0 * torch.randn(5, generator=gen(3)))


def test_the_likelihoods_are_the_textbook_ones():
    m = V.MLPVAE(4, 2, width=8, likelihood="bernoulli")
    x, out = torch.tensor([[0.0, 1.0, 1.0, 0.0]]), torch.tensor([[0.3, -1.0, 2.0, 0.0]])
    bce = -(x * torch.log(torch.sigmoid(out)) + (1 - x) * torch.log(1 - torch.sigmoid(out))).sum()
    assert torch.allclose(m.nll(x, out), bce.view(1), atol=1e-5)
    g = V.MLPVAE(4, 2, width=8, likelihood="gaussian")
    with torch.no_grad():
        g.obs_logvar.fill_(math.log(0.25))
    normal = torch.distributions.Normal(out, 0.5).log_prob(x).sum()
    assert torch.allclose(g.nll(x, out), -normal.view(1), atol=1e-5)


def test_shapes_and_latent_sizes():
    m = V.MLPVAE(784, 8, width=32, shape=(1, 28, 28))
    x = torch.rand(3, 1, 28, 28)
    out, mean, logvar, z = m(x, gen())
    assert out.shape == x.shape and mean.shape == (3, 8) and m.generate(2, gen()).shape == (2, 1, 28, 28)
    c = V.ConvVAE(1, latent_channels=4, width=8, halvings=2)
    out, mean, logvar, z = c(torch.randn(3, 1, 16, 12), gen())
    assert out.shape == (3, 1, 16, 12) and z.shape == (3, 4, 4, 3)
    assert c.generate(2, gen(), size=(8, 8)).shape == (2, 1, 8, 8)
    with pytest.raises(ValueError):
        c.encode(torch.randn(1, 1, 10, 10))


def test_free_bits_floor_each_latent_number():
    m = V.MLPVAE(4, 3, width=8, likelihood="gaussian")
    x = torch.randn(16, 4)
    plain = V.elbo_terms(m, x, gen(1))
    floored = V.elbo_terms(m, x, gen(1), free_bits=50.0)
    assert float(plain["kl"].detach()) == float(floored["kl"].detach())  # the KL reported is the true one
    assert math.isclose(float((floored["loss"] - floored["rec"]).detach()), 150.0, rel_tol=1e-6)
    floored["loss"].backward()
    assert float(m.encoder[-1].weight.grad.abs().max()) > 0  # through the reconstruction only


def test_the_elbo_is_minus_rec_minus_kl():
    m = V.MLPVAE(4, 3, width=8, likelihood="gaussian")
    t = V.elbo_terms(m, torch.randn(16, 4), gen(1), beta=0.5)
    assert math.isclose(float(t["elbo"]), -float(t["rec"] + t["kl"]), rel_tol=1e-6)
    assert math.isclose(float(t["loss"]), float(t["rec"] + 0.5 * t["kl"]), rel_tol=1e-6)


class LinearGaussian(torch.nn.Module):
    """z ~ N(0, 1), x | z ~ N(w z, s^2): log p(x) and the posterior are exact."""

    def __init__(self, w=2.0, s=0.5, exact_posterior=True):
        super().__init__()
        self.w, self.s, self.exact = w, s, exact_posterior

    def encode(self, x):
        prec = 1 + self.w ** 2 / self.s ** 2
        mean = (self.w / self.s ** 2) * x / prec
        logvar = torch.full_like(x, -math.log(prec))
        if not self.exact:
            mean, logvar = 0.5 * mean, logvar + 1.0
        return mean, logvar

    def decode(self, z):
        return self.w * z

    def nll(self, x, out):
        return (0.5 * (math.log(2 * math.pi * self.s ** 2) + (x - out) ** 2 / self.s ** 2)).sum(1)

    def exact_log_p(self, x):
        var = self.w ** 2 + self.s ** 2
        return (-0.5 * (math.log(2 * math.pi * var) + x ** 2 / var)).sum(1)


def test_importance_weighting_is_exact_with_the_true_posterior():
    m = LinearGaussian()
    x = torch.randn(10, 1, generator=gen(2)) * 2
    assert torch.allclose(V.iw_log_likelihood(m, x, gen(), k=1), m.exact_log_p(x), atol=1e-4)


def test_importance_weighting_tightens_with_k_and_stays_below_the_truth():
    m = LinearGaussian(exact_posterior=False)
    x = torch.randn(400, 1, generator=gen(2)) * 2
    exact = float(m.exact_log_p(x).mean())
    est = [float(V.iw_log_likelihood(m, x, gen(5), k=k).mean()) for k in (1, 8, 256)]
    assert est[0] < est[1] < est[2] < exact + 0.01 and exact - est[2] < 0.05


def test_mutant_without_the_log_k_is_caught():
    m = LinearGaussian()
    x = torch.randn(10, 1, generator=gen(2))
    good = V.iw_log_likelihood(m, x, gen(), k=16)
    mutant = good + math.log(16)  # what forgetting "- log k" would print
    assert torch.allclose(good, m.exact_log_p(x), atol=1e-4)
    assert not torch.allclose(mutant, m.exact_log_p(x), atol=1e-2)


def test_train_vae_is_reproducible_and_beta_warms_up():
    x = torch.rand(64, 4, generator=gen(1)).round()
    runs = [V.train_vae(V.MLPVAE(4, 2, width=8), x, 4, batch=8, beta_warmup=2) for _ in range(2)]
    assert runs[0] == runs[1] and len(runs[0]["rec"]) == 4


def test_latent_scale_gives_unit_variance():
    c = V.ConvVAE(1, latent_channels=2, width=8, halvings=1)
    x = torch.randn(16, 1, 8, 8, generator=gen())
    with torch.no_grad():
        z = c.encode(x)[0] * V.latent_scale(c, x)
    assert abs(float(z.std()) - 1.0) < 1e-5
