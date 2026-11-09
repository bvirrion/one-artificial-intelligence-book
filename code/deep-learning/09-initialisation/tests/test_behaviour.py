"""lab/nets.py's initialisers and the chapter's claims, on small runs, with mutants."""
import math

import pytest
import torch
from lab.images import load_digits
from lab.nets import init_kaiming, init_xavier
from torch import nn
from torch.nn import functional as F


def test_xavier_and_kaiming_variances_and_zero_biases():
    torch.manual_seed(0)
    model = init_xavier(nn.Sequential(nn.Linear(400, 200), nn.Tanh(), nn.Linear(200, 10)))
    assert model[0].weight.var().item() == pytest.approx(2 / 600, rel=0.05)
    assert model[0].bias.abs().max().item() == 0.0
    model = init_kaiming(nn.Sequential(nn.Linear(400, 200), nn.ReLU(), nn.Conv2d(3, 8, 3)))
    assert model[0].weight.var().item() == pytest.approx(2 / 400, rel=0.05)
    assert model[2].weight.var().item() == pytest.approx(2 / 27, rel=0.2)
    assert model[2].bias.abs().max().item() == 0.0


def test_xavier_gain_scales_the_std():
    torch.manual_seed(0)
    model = init_xavier(nn.Sequential(nn.Linear(500, 500)), gain=5 / 3)
    assert model[0].weight.std().item() == pytest.approx(5 / 3 * math.sqrt(2 / 1000), rel=0.03)


def relu_stack_size(variance_times_n, depth=20, width=256):
    torch.manual_seed(0)
    h = torch.randn(512, width)
    for _ in range(depth):
        h = torch.relu(h @ (torch.randn(width, width) * math.sqrt(variance_times_n / width)).T)
    return h.pow(2).mean().item()


def test_kaiming_holds_the_signal_and_the_mutant_without_the_two_does_not():
    assert 0.3 < relu_stack_size(2.0) < 3.0
    assert relu_stack_size(1.0) < 1e-4


def test_relu_halves_the_second_moment():
    z = torch.randn(200_000, generator=torch.Generator().manual_seed(0))
    assert (z.relu().pow(2).mean() / z.var()).item() == pytest.approx(0.5, abs=0.01)


def test_forward_variance_of_one_linear_layer():
    torch.manual_seed(0)
    x, w = torch.randn(4096, 300), torch.randn(50, 300) * 0.05
    assert (x @ w.T).var().item() == pytest.approx(300 * 0.05**2, rel=0.05)


def run_equal_start(value, lr=0.1, steps=100):
    train_x, train_y, _, _ = load_digits()
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 8), nn.Tanh(), nn.Linear(8, 10))
    if value is not None:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(value)
    start = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(model(train_x.flatten(1)), train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, start


def test_equal_start_keeps_units_equal_and_random_start_does_not():
    model, _ = run_equal_start(0.01)
    w = model[0].weight
    assert (w - w[0]).abs().max().item() < 1e-5
    model, _ = run_equal_start(None)
    w = model[0].weight
    assert (w - w[0]).abs().max().item() > 0.1


def test_zero_start_moves_only_the_output_bias():
    model, start = run_equal_start(0.0)
    moved = [(p - s).abs().max().item() for p, s in zip(model.parameters(), start, strict=True)]
    assert moved[:3] == [0.0, 0.0, 0.0] and moved[3] > 0


def test_default_linear_variance_is_a_third_over_n():
    torch.manual_seed(0)
    weight = nn.Linear(1024, 1024).weight
    assert 1024 * weight.var().item() == pytest.approx(1 / 3, rel=0.02)


def test_new_parameter_after_the_optimiser_is_not_trained_and_in_place_is():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model.weight = nn.Parameter(torch.ones(2, 4))
    model(torch.ones(3, 4)).sum().backward()
    opt.step()
    assert model.weight.abs().sub(1).abs().max().item() == 0.0
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with torch.no_grad():
        model.weight.fill_(1.0)
    model(torch.ones(3, 4)).sum().backward()
    opt.step()
    assert model.weight.sub(1).abs().max().item() > 0.1


def test_a_dead_unit_gets_no_gradient():
    layer = nn.Linear(3, 2)
    with torch.no_grad():
        layer.weight.fill_(0.1)
        layer.bias.copy_(torch.tensor([-10.0, 0.0]))
    torch.relu(layer(torch.rand(16, 3))).sum().backward()
    assert layer.weight.grad[0].abs().max().item() == 0.0 and layer.weight.grad[1].abs().max().item() > 0


def test_orthogonal_product_keeps_every_length():
    torch.manual_seed(0)
    product = torch.eye(32)
    for _ in range(50):
        product = nn.init.orthogonal_(torch.empty(32, 32)) @ product
    s = torch.linalg.svdvals(product)
    assert (s - 1).abs().max().item() < 1e-4


def test_depth_budget_at_half():
    torch.manual_seed(0)
    h = torch.randn(512, 256)
    first, depth = h.pow(2).mean().sqrt().item(), 0
    while h.pow(2).mean().sqrt().item() > first / 1000:
        h = torch.relu(h @ (torch.randn(256, 256) * (2**0.5 * 0.5 / 16)).T)
        depth += 1
    assert abs(depth - math.log(1000) / math.log(2)) <= 1.5
