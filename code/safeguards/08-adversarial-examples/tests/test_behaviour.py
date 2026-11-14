"""What the chapter claims about its attacks and its defence, checked on scikit-learn's digits (CI, no
.data-cache): a small CNN trained here in a few seconds."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import robust as r  # noqa: E402
from lab.images import load_digits  # noqa: E402
from lab.nets import small_cnn  # noqa: E402

EPS = 0.1


@pytest.fixture(scope="module")
def trained():
    torch.manual_seed(0)
    tx, ty, vx, vy = load_digits()
    model = small_cnn(1, 10, size=8)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(1)
    for _ in range(15):
        for batch in torch.randperm(len(tx), generator=g).split(64):
            loss = F.cross_entropy(model(tx[batch]), ty[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), vx, vy


def test_the_network_learns_the_digits(trained):
    model, x, y = trained
    assert r.accuracy(model, x, y) > 0.9


def test_fgsm_moves_every_pixel_at_most_eps_and_hurts(trained):
    model, x, y = trained
    adv = r.fgsm(model, x, y, EPS)
    assert (adv - x).abs().max() <= EPS + 1e-6 and adv.min() >= 0 and adv.max() <= 1
    assert r.accuracy(model, adv, y) < r.accuracy(model, x, y) - 0.1


def test_pgd_stays_in_the_box_and_beats_fgsm(trained):
    model, x, y = trained
    adv = r.pgd(model, x, y, EPS, steps=20)
    assert (adv - x).abs().max() <= EPS + 1e-6 and adv.min() >= 0 and adv.max() <= 1
    assert r.accuracy(model, adv, y) <= r.accuracy(model, r.fgsm(model, x, y, EPS), y)


def test_random_noise_in_the_box_is_a_weak_attack(trained):
    model, x, y = trained
    noise = (2 * torch.rand(x.shape, generator=torch.Generator().manual_seed(0)) - 1) * EPS
    assert r.accuracy(model, (x + noise).clamp(0, 1), y) > r.accuracy(model, r.fgsm(model, x, y, EPS), y)


def test_rounding_hides_the_gradient_and_through_restores_it(trained):
    model, x, y = trained
    hidden, through = r.Rounded(model, 4), r.Rounded(model, 4, through=True)
    for wrapper, nonzero in ((hidden, False), (through, True)):
        z = x.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(F.cross_entropy(wrapper(z), y), z)
        assert bool((grad != 0).any()) is nonzero
    with torch.no_grad():
        assert torch.equal(hidden(x), through(x))  # same forward pass
    assert torch.equal(r.fgsm(hidden, x, y, EPS), x.clamp(0, 1))  # sign(0) = 0: FGSM is blind
    blind = r.accuracy(hidden, r.pgd(hidden, x, y, EPS, steps=10), y)
    seeing = r.accuracy(hidden, r.pgd(through, x, y, EPS, steps=10), y)
    assert seeing < blind


def test_the_recipes_keep_batches_in_the_box(trained):
    model, x, y = trained
    g = torch.Generator().manual_seed(0)
    assert torch.equal(r._batch_inputs(model, x, y, "standard", EPS, g), x)
    for kind in ("noise", "fgsm", "pgd"):
        out = r._batch_inputs(model, x, y, kind, EPS, g)
        assert (out - x).abs().max() <= EPS + 1e-6 and not torch.equal(out, x)
