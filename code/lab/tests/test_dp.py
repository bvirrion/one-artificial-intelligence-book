"""lab.dp: the mechanisms, per-example clipping, the accountant against published values, and federated averaging,
checked fast on tiny models."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from lab.dp import (
    clip_and_sum,
    dp_step,
    fedavg,
    gaussian,
    laplace,
    per_example_grads,
    poisson_batches,
    rdp_epsilon,
    rdp_sampled_gaussian,
)


def linear(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Linear(4, 3)


def test_the_mechanisms_have_the_stated_scales():
    rng = np.random.default_rng(0)
    lap = laplace(np.zeros(200_000), 1.0, 0.5, rng)
    gau = gaussian(np.zeros(200_000), 2.0, 1.5, rng)
    assert np.mean(np.abs(lap)) == pytest.approx(2.0, rel=0.02) and np.std(gau) == pytest.approx(3.0, rel=0.02)


def test_per_example_grads_match_one_backward_per_example():
    model, x, y = linear(), torch.randn(5, 4), torch.tensor([0, 1, 2, 0, 1])
    grads = per_example_grads(model, F.cross_entropy, x, y)
    for i in range(5):
        model.zero_grad()
        F.cross_entropy(model(x[i:i + 1]), y[i:i + 1]).backward()
        assert torch.allclose(grads["weight"][i], model.weight.grad, atol=1e-6)


def test_clipping_bounds_every_example():
    grads = {"w": torch.tensor([[3.0, 4.0], [0.3, 0.4]])}
    total, norms = clip_and_sum(grads, 1.0)
    assert norms.tolist() == pytest.approx([5.0, 0.5]) and total["w"].tolist() == pytest.approx([0.9, 1.2])


def test_one_example_moves_the_step_by_at_most_lr_clip_over_batch():
    x, y = torch.randn(8, 4), torch.randint(3, (8,))
    x2, y2 = x.clone(), y.clone()
    x2[0] *= 1000.0  # change one example drastically
    moves = []
    for xs, ys in ((x, y), (x2, y2)):
        model = linear()
        dp_step(model, F.cross_entropy, xs, ys, clip=0.1, sigma=0.0, lr=1.0, generator=torch.Generator())
        moves.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    assert float((moves[0] - moves[1]).norm()) <= 2 * 0.1 / 8 + 1e-6


def test_the_batch_mutant_lets_one_example_move_the_step_further():
    x, y = torch.randn(8, 4), torch.randint(3, (8,))
    x2 = x.clone()
    x2[0] *= 1000.0
    moves = []
    for xs in (x, x2):
        model = linear()
        dp_step(model, F.cross_entropy, xs, y, clip=0.1, sigma=0.0, lr=1.0, generator=torch.Generator(), where="batch")
        moves.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    assert float((moves[0] - moves[1]).norm()) > 2 * 0.1 / 8
    with pytest.raises(ValueError):
        dp_step(linear(), F.cross_entropy, x, y, 0.1, 0.0, 1.0, torch.Generator(), where="none")


def test_the_batch_mutant_without_clipping_is_plain_sgd():
    x, y = torch.randn(8, 4), torch.randint(3, (8,))
    a, b = linear(), linear()
    dp_step(a, F.cross_entropy, x, y, clip=1e9, sigma=0.0, lr=0.5, generator=torch.Generator(), where="batch")
    F.cross_entropy(b(x), y).backward()
    with torch.no_grad():
        for p in b.parameters():
            p -= 0.5 * p.grad
    assert torch.allclose(a.weight, b.weight, atol=1e-6) and torch.allclose(a.bias, b.bias, atol=1e-6)


def test_poisson_batches_have_the_expected_size():
    sizes = [len(b) for b in poisson_batches(1000, 0.05, 400, torch.Generator().manual_seed(0))]
    assert np.mean(sizes) == pytest.approx(50, rel=0.03)


@pytest.mark.parametrize("sigma,epochs,published", [(1.1, 60, 3.01), (1.3, 15, 1.19), (0.7, 45, 7.10)])
def test_the_accountant_matches_tensorflow_privacy_tutorial(sigma, epochs, published):
    """60,000 examples, batches of 256, delta 1e-5; the published values also try fractional orders."""
    eps, _ = rdp_epsilon(256 / 60000, sigma, int(epochs * 60000 / 256), 1e-5)
    assert eps == pytest.approx(published, abs=0.03)


def test_full_batch_rdp_is_the_gaussian_mechanism():
    assert rdp_sampled_gaussian(1.0, 2.0, 5) == pytest.approx(5 / 8)
    assert rdp_sampled_gaussian(0.0, 2.0, 5) == 0.0
    # order 2: (1-q)^2 + 2q(1-q) + q^2 e^(1/sigma^2) = 1 + q^2 (e^(1/sigma^2) - 1)
    assert rdp_sampled_gaussian(0.5, math.sqrt(2), 2) == pytest.approx(math.log(1 + 0.25 * (math.exp(0.5) - 1)))
    assert rdp_sampled_gaussian(0.01, 1.0, 8) < rdp_sampled_gaussian(0.1, 1.0, 8) < 8 / 2


def test_fedavg_with_one_client_and_one_step_is_sgd():
    x, y = torch.randn(16, 4), torch.randint(3, (16,))
    a = fedavg(linear(), [(x, y)], rounds=1, local_steps=1, lr=0.1, seed=0, batch=16)
    b = linear()
    g = torch.Generator().manual_seed(0)
    torch.randperm(1, generator=g)
    i = torch.randint(16, (16,), generator=g)
    F.cross_entropy(b(x[i]), y[i]).backward()
    with torch.no_grad():
        for p in b.parameters():
            p -= 0.1 * p.grad
    assert torch.allclose(a.weight, b.weight, atol=1e-6)
