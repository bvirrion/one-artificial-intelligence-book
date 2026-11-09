"""The chapter's claims about losses, on small runs, with mutants."""
import math

import pytest
import torch
from lab.images import load_digits
from lab.nets import mlp
from torch import nn
from torch.nn import functional as F


def two_logits(value):
    z = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    return z, torch.stack([z, torch.tensor(0.0, dtype=torch.float64)]).unsqueeze(0)


def gradient(value, loss):
    z, logits = two_logits(value)
    if loss == "ce":
        out = F.cross_entropy(logits, torch.tensor([0]))
    else:
        out = F.mse_loss(F.softmax(logits, dim=1), torch.tensor([[1.0, 0.0]], dtype=torch.float64))
    return torch.autograd.grad(out, z)[0].item()


@pytest.mark.parametrize("classes", [2, 10, 100])
def test_first_loss_is_log_of_classes(classes):
    torch.manual_seed(0)
    model = nn.Linear(32, classes)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    x, y = torch.randn(64, 32), torch.randint(0, classes, (64,))
    assert F.cross_entropy(model(x), y).item() == pytest.approx(math.log(classes), abs=1e-5)


@pytest.mark.parametrize("value", [-8.0, -4.0, -2.0, 0.0, 2.0, 4.0])
def test_ratio_is_two_p_one_minus_p(value):
    p = math.exp(value) / (math.exp(value) + 1)
    assert gradient(value, "se") / gradient(value, "ce") == pytest.approx(2 * p * (1 - p))
    assert gradient(value, "ce") == pytest.approx(-(1 - p))


def test_mutant_ratio_without_the_factor_two_is_caught():
    p = math.exp(-2.0) / (math.exp(-2.0) + 1)
    assert gradient(-2.0, "se") / gradient(-2.0, "ce") != pytest.approx(p * (1 - p))


def test_many_classes_ratio():
    z = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
    logits = torch.cat([z.unsqueeze(0), torch.zeros(9, dtype=torch.float64)]).unsqueeze(0)
    p = F.softmax(logits, dim=1)[0, 0].item()
    target = F.one_hot(torch.tensor([0]), 10).double()
    se = torch.autograd.grad(F.mse_loss(F.softmax(logits, dim=1), target), z)[0].item()
    assert se == pytest.approx(-2 * p * (1 - p) ** 2 / 9)


def recover(loss_fn, steps=60):
    train_x, train_y, test_x, test_y = load_digits()
    torch.manual_seed(0)
    model = mlp((64, 32, 10))
    with torch.no_grad():
        model[-1].bias[9] += 12.0
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(steps):
        loss = loss_fn(model(train_x.flatten(1)), train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (model(test_x.flatten(1)).argmax(1) == test_y).float().mean().item()


def test_planted_start_recovers_only_under_cross_entropy():
    assert recover(F.cross_entropy) > 0.8
    assert recover(lambda z, y: F.mse_loss(F.softmax(z, dim=1), F.one_hot(y, 10).float())) < 0.2


def test_log_of_softmax_is_nan_and_log_softmax_is_not():
    for fn, finite in ((lambda z: torch.log(F.softmax(z, dim=1))[0, 1], False), (lambda z: F.log_softmax(z, dim=1)[0, 1], True)):
        z = torch.tensor([[1000.0, 0.0]], requires_grad=True)
        (-fn(z)).backward()
        assert torch.isfinite(z.grad).all().item() is finite


def test_our_log_sum_exp_agrees_and_the_unshifted_mutant_overflows():
    z = torch.randn(16, 10) * 100.0
    top = z.max(dim=1, keepdim=True).values
    ours = (z - top) - (z - top).exp().sum(dim=1, keepdim=True).log()
    assert (ours - F.log_softmax(z, dim=1)).abs().max() < 1e-4
    assert torch.isinf(z - z.exp().sum(dim=1, keepdim=True).log()).any()


def test_bce_on_a_sigmoid_has_a_silent_near_zero_gradient():
    z = torch.tensor([-50.0], requires_grad=True)
    F.binary_cross_entropy(torch.sigmoid(z), torch.ones(1)).backward()
    assert z.grad.abs().item() < 1e-8
    z = torch.tensor([-50.0], requires_grad=True)
    F.binary_cross_entropy_with_logits(z, torch.ones(1)).backward()
    assert z.grad.item() == pytest.approx(-1.0)


@pytest.mark.parametrize("classes,floor", [(2, 0.3133), (10, 1.4612), (100, 3.6222)])
def test_softmax_twice_floor(classes, floor):
    best = F.one_hot(torch.tensor([0]), classes).float() * 100.0
    assert F.cross_entropy(F.softmax(best, dim=1), torch.tensor([0])).item() == pytest.approx(floor, abs=1e-4)


def test_targets_kinds():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    hot = F.one_hot(torch.tensor([0, 1]), 3).float()
    base = F.cross_entropy(logits, torch.tensor([0, 1])).item()
    assert F.cross_entropy(logits, hot).item() == pytest.approx(base)
    assert F.cross_entropy(logits, 5 * hot).item() == pytest.approx(5 * base)
    assert F.cross_entropy(logits, -hot).item() == pytest.approx(-base)
    with pytest.raises(RuntimeError, match="Long"):
        F.cross_entropy(logits, torch.tensor([0.0, 1.0]))


def test_sum_gradient_is_batch_times_mean():
    torch.manual_seed(0)
    layer = nn.Linear(4, 3)
    x, y = torch.randn(64, 4), torch.randint(0, 3, (64,))
    mean = torch.autograd.grad(F.cross_entropy(layer(x), y), layer.weight)[0]
    total = torch.autograd.grad(F.cross_entropy(layer(x), y, reduction="sum"), layer.weight)[0]
    assert (total - 64 * mean).abs().max() < 1e-4
    assert (total - mean).abs().max() > 1e-2


def test_huber_is_squared_inside_delta_and_linear_outside():
    a = torch.tensor([0.5, 3.0])
    values = F.huber_loss(a, torch.zeros(2), reduction="none", delta=1.0)
    assert values.tolist() == pytest.approx([0.125, 2.5])


def test_gaussian_nll_at_unit_variance_gives_half_the_squared_error_gradient():
    mu = torch.tensor([0.3], requires_grad=True)
    y = torch.tensor([1.0])
    grad_nll = torch.autograd.grad((0.5 * (y - mu) ** 2).sum(), mu)[0]
    mu2 = torch.tensor([0.3], requires_grad=True)
    grad_se = torch.autograd.grad(((y - mu2) ** 2).sum(), mu2)[0]
    assert grad_nll.item() == pytest.approx(grad_se.item() / 2)


def test_temperature_keeps_the_order_of_logits():
    z = torch.randn(32, 10)
    assert (z.argmax(1) == (z / 2.018).argmax(1)).all()
    assert F.softmax(z / 2.018, dim=1).max(1).values.mean() < F.softmax(z, dim=1).max(1).values.mean()
