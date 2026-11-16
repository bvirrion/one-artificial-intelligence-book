"""The chapter's pieces on small inputs: KL, ELBO, estimators, collapse model, IW and refinement."""
import sys
from pathlib import Path

import pytest
import torch
from lab.vae import MLPVAE, elbo_terms, gaussian_kl, iw_log_likelihood

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s02_encoder_dist import kl_monte_carlo, kl_to_standard  # noqa: E402
from s03_elbo import elbo  # noqa: E402
from s04_reparam import gradients  # noqa: E402
from s07_sample import sharpness  # noqa: E402
from s09_active import active_units  # noqa: E402
from s10_collapse import DigitVAE, train  # noqa: E402
from s12_iw import iw_by_hand  # noqa: E402
from s13_gap import elbo_of, refine  # noqa: E402


def images(n, seed=0):
    return torch.rand(n, 784, generator=torch.Generator().manual_seed(seed))


def test_kl_is_zero_at_the_prior_and_matches_the_lab_and_monte_carlo():
    mean = torch.tensor([0.0, 1.0, -0.5], dtype=torch.float64)
    logvar = torch.tensor([0.0, -1.0, 0.7], dtype=torch.float64)
    assert torch.allclose(kl_to_standard(mean, logvar), gaussian_kl(mean, logvar))
    assert kl_to_standard(torch.zeros(1), torch.zeros(1)).item() == 0
    mc = kl_monte_carlo(mean, logvar, 50_000, torch.Generator().manual_seed(0))
    assert torch.allclose(mc, kl_to_standard(mean, logvar), atol=0.03)


def test_the_elbo_by_hand_is_the_lab_elbo_with_the_same_draws():
    model, x = MLPVAE(784, 4), images(8)
    with torch.no_grad():
        rec, kl, bound = elbo(model, x, torch.Generator().manual_seed(3))
        lab = elbo_terms(model, x, torch.Generator().manual_seed(3))
    assert torch.allclose(rec, lab["rec"]) and torch.allclose(kl, lab["kl"])
    assert torch.allclose(bound, lab["elbo"])


def test_the_reparameterised_gradient_has_far_less_variance():
    r, s = gradients(MLPVAE(784, 4), images(1)[0], 200, torch.Generator().manual_seed(0))
    assert r.shape == s.shape == (200, 4)
    assert s.var(0).sum() > 100 * r.var(0).sum()


def test_active_units_counts_units_whose_mean_varies():
    class Stub:
        def encode(self, x):
            mean = torch.zeros(len(x), 4)
            mean[:, 0] = torch.linspace(-1, 1, len(x))  # varies: active
            mean[:, 1] = 0.01 * torch.linspace(-1, 1, len(x))  # variance far below 0.01
            return mean, torch.zeros_like(mean)
    assert active_units(Stub(), torch.zeros(50, 784)) == 1


def test_sharpness_is_zero_for_a_flat_image():
    assert sharpness(torch.full((3, 784), 0.4)) == 0
    stripes = torch.tensor([0.0, 1.0] * 392).repeat(2, 1)
    assert sharpness(stripes) == 1


@pytest.mark.parametrize("head", ["factorised", "pixelcnn"])
def test_the_digit_vae_terms_and_the_pixelcnn_head_is_causal(head):
    model = DigitVAE(head=head, width=8)
    x = torch.randint(17, (4, 1, 8, 8), generator=torch.Generator().manual_seed(0))
    rec, kl = model.terms(x, torch.Generator().manual_seed(0))
    assert rec.ndim == 0 and kl.shape == (8,) and rec.item() > 0
    if head == "pixelcnn":
        z = torch.randn(1, 8, generator=torch.Generator().manual_seed(1))
        xf = x[:1].float().requires_grad_(True)
        logits = model.logits(xf, z)
        (g,) = torch.autograd.grad(logits[0, :, 3, 4].sum(), xf)
        later = g[0, 0].flatten()[3 * 8 + 4:]
        assert later.abs().sum() == 0


def test_training_with_free_bits_runs_and_returns_an_eval_model():
    x = torch.randint(17, (32, 1, 8, 8), generator=torch.Generator().manual_seed(0))
    model = train(DigitVAE(head="factorised"), x, steps=3, free_bits=0.5, warmup=2)
    assert not model.training


def test_iw_by_hand_is_the_lab_estimate_and_k1_is_below_k_many():
    model, x = MLPVAE(784, 4), images(6)
    a = iw_by_hand(model, x, 5, torch.Generator().manual_seed(0))
    b = iw_log_likelihood(model, x, torch.Generator().manual_seed(0), k=5)
    assert torch.allclose(a, b, atol=1e-4)
    one = iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=1).mean()
    many = iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=200).mean()
    assert many > one


def test_refinement_raises_each_images_elbo():
    model, x = MLPVAE(784, 4), images(5)
    better = refine(model, x, steps=30)
    with torch.no_grad():
        before = elbo_of(model, x, *model.encode(x), torch.Generator().manual_seed(2), 50)
        after = elbo_of(model, x, *better, torch.Generator().manual_seed(2), 50)
    assert after.mean() > before.mean()
