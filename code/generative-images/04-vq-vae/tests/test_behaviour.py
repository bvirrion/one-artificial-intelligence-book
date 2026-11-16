"""The chapter's pieces on small inputs: quantiser, straight-through, the three terms, hooks, prior."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_quantise import lloyd, quantise  # noqa: E402
from s02_no_grad import TinyVQ, grad_norm  # noqa: E402
from s03_straight_through import StraightThroughVQ, straight_through  # noqa: E402
from s04_losses import vq_terms  # noqa: E402
from s05_train import VQVAE, train  # noqa: E402
from s06_collapse import counts, usage  # noqa: E402
from s08_ema import ema_codebook  # noqa: E402
from s09_reset import reset_dead  # noqa: E402
from s11_prior import CodePrior, MaskedConv2d  # noqa: E402
from s12_sample import sample  # noqa: E402


def images(n, seed=0):
    return torch.rand(n, 1, 28, 28, generator=torch.Generator().manual_seed(seed))


def test_quantise_picks_the_nearest_code_and_lloyd_never_raises_the_error():
    z = torch.randn(300, 2, generator=torch.Generator().manual_seed(0))
    book = torch.randn(5, 2, generator=torch.Generator().manual_seed(1))
    q, idx = quantise(z, book)
    assert torch.equal(q, book[idx])
    assert torch.all(((z - q) ** 2).sum(1) <= ((z[:, None] - book) ** 2).sum(2).min(1).values + 1e-6)
    before = ((z - q) ** 2).sum(1).mean()
    after = ((z - quantise(z, lloyd(z, book, 5))[0]) ** 2).sum(1).mean()
    assert after <= before


def test_no_gradient_reaches_the_encoder_without_straight_through():
    x = torch.randn(64, 2, generator=torch.Generator().manual_seed(0))
    for cls, reaches in ((TinyVQ, "none"), (StraightThroughVQ, "some")):
        model = cls()
        ((model(x) - x) ** 2).sum().backward()
        assert (grad_norm(model.enc) == "none") == (reaches == "none")


def test_straight_through_forwards_q_and_copies_the_gradient():
    z = torch.randn(4, 3, requires_grad=True)
    q = torch.randn(4, 3)
    out = straight_through(z, q)
    assert torch.allclose(out, q)
    (out * torch.arange(12.0).view(4, 3)).sum().backward()
    assert torch.equal(z.grad, torch.arange(12.0).view(4, 3))


def test_the_codebook_term_moves_only_codes_and_commitment_only_the_encoder():
    z = torch.randn(10, 2, requires_grad=True)
    book = torch.randn(4, 2, requires_grad=True)
    _, _, codebook_loss, commitment = vq_terms(z, book)
    codebook_loss.backward(retain_graph=True)
    assert z.grad is None and book.grad is not None
    book.grad = None
    commitment.backward()
    assert z.grad is not None and book.grad is None
    assert torch.allclose(codebook_loss, commitment)  # equal values, different gradients


def test_vqvae_shapes_and_usage():
    model = VQVAE(codes=16)
    out, idx, *_ = model(images(3))
    assert out.shape == (3, 1, 28, 28) and idx.shape == (3, 7, 7) and idx.max() < 16
    assert torch.allclose(model.decode(idx), out, atol=1e-6)
    assert counts(model, images(3)).sum() == 3 * 49
    error, used, perplexity = usage(model, images(3))
    assert 1 <= perplexity <= used <= 16 and error > 0


def test_ema_and_reset_hooks_run_and_reset_revives_codes():
    x = images(64, 1)
    model, _ = train(VQVAE(codes=64), x, steps=6, codebook_term=False, every=ema_codebook())
    assert torch.isfinite(model.codebook).all()
    model = VQVAE(codes=64)
    before = usage(model, x)[1]
    model, _ = train(model, x, steps=4, every=reset_dead(every_steps=2, stop=4))
    assert usage(model, x)[1] > before


def test_prior_is_causal_and_samples_valid_codes():
    conv = MaskedConv2d(1, 1, 5, "A")
    assert conv.mask[0, 0, 2, 2] == 0 and conv.mask[0, 0, 2, 1] == 1 and conv.mask[0, 0, 3].sum() == 0
    prior = CodePrior(codes=32, width=8)
    a = torch.randint(32, (1, 7, 7), generator=torch.Generator().manual_seed(0))
    b = a.clone()
    b[0, 4, 4] = (a[0, 4, 4] + 1) % 32
    with torch.no_grad():
        la, lb = prior(a), prior(b)
    assert torch.allclose(la[..., :4, :], lb[..., :4, :]) and torch.allclose(la[..., 4, :5], lb[..., 4, :5])
    idx = sample(prior, 2, torch.Generator().manual_seed(1))
    assert idx.shape == (2, 7, 7) and idx.max() < 32
