"""Normalisation layers and the chapter's failures, on small runs, with mutants."""
import copy

import pytest
import torch
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F


def batch_norm(x, gamma, beta, eps=1e-5):
    return gamma * (x - x.mean(0)) / torch.sqrt(x.var(0, correction=0) + eps) + beta


def test_batch_norm_from_scratch_matches_and_the_unbiased_mutant_does_not():
    torch.manual_seed(0)
    x = torch.randn(8, 5) * 3 + 2
    layer = nn.BatchNorm1d(5)
    assert (batch_norm(x, layer.weight, layer.bias) - layer(x)).abs().max().item() < 1e-5
    unbiased = layer.weight * (x - x.mean(0)) / torch.sqrt(x.var(0) + 1e-5) + layer.bias
    assert (unbiased - layer(x)).abs().max().item() > 1e-2


def test_layer_norm_is_per_example():
    torch.manual_seed(0)
    x = torch.randn(16, 7)
    layer = nn.LayerNorm(7)
    assert torch.equal(layer(x[:1]), layer(x)[:1])
    assert (layer(x) - (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, correction=0) + 1e-5)).abs().max() < 1e-5


def test_batch_of_one_crashes_only_in_training_mode():
    layer = nn.BatchNorm1d(3)
    with pytest.raises(ValueError, match="more than 1 value per channel"):
        layer(torch.randn(1, 3))
    layer.eval()
    assert layer(torch.randn(1, 3)).shape == (1, 3)


def test_running_mean_follows_the_momentum_rule():
    layer = nn.BatchNorm1d(1)
    values = [3.0, 5.0, 1.0]
    expected = 0.0
    for v in values:
        layer(torch.tensor([[v - 1.0], [v + 1.0]]))
        expected = 0.9 * expected + 0.1 * v
    assert layer.running_mean.item() == pytest.approx(expected)


def trained_model():
    train_x, train_y, test_x, test_y = load_digits()
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(100):
        batch = torch.randint(0, len(train_x), (32,))
        loss = F.cross_entropy(model(train_x[batch].flatten(1)), train_y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, test_x.flatten(1), test_y


def test_eval_mode_ignores_batch_mates_and_training_mode_does_not():
    model, tx, _ = trained_model()
    with torch.no_grad():
        model.eval()
        assert torch.allclose(model(tx[:1].repeat(2, 1))[0], model(tx[:16])[0], atol=1e-5)
        model.train()
        assert not torch.allclose(model(tx[[0, 1]])[0], model(tx[[0, 2]])[0], atol=1e-3)


def test_a_pass_in_training_mode_under_no_grad_changes_the_statistics():
    model, tx, _ = trained_model()
    before = model[1].running_mean.clone()
    model.train()
    with torch.no_grad():
        model(1 - tx[:64])
    assert (model[1].running_mean - before).abs().max().item() > 1e-2
    frozen = copy.deepcopy(model).eval()
    stats = frozen[1].running_mean.clone()
    with torch.no_grad():
        frozen(1 - tx[:64])
    assert torch.equal(frozen[1].running_mean, stats)


def test_sorted_batches_remove_the_class():
    torch.manual_seed(0)
    x = torch.randn(64, 4) + 3.0
    layer = nn.BatchNorm1d(4)
    assert layer(x).mean(0).abs().max().item() < 1e-5


def test_fold_batch_norm_into_linear():
    torch.manual_seed(0)
    linear, norm = nn.Linear(6, 4), nn.BatchNorm1d(4)
    for _ in range(5):
        norm(linear(torch.randn(16, 6) + 1))
    norm.eval()
    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    weight = linear.weight * scale[:, None]
    bias = (linear.bias - norm.running_mean) * scale + norm.bias
    x = torch.randn(5, 6)
    with torch.no_grad():
        assert (x @ weight.T + bias - norm(linear(x))).abs().max().item() < 1e-5


def test_group_norm_with_one_group_is_layer_norm():
    torch.manual_seed(0)
    x = torch.randn(3, 6, 5)
    a = nn.GroupNorm(1, 6, affine=False)(x)
    b = nn.LayerNorm([6, 5], elementwise_affine=False)(x)
    assert (a - b).abs().max().item() < 1e-5
    assert (nn.GroupNorm(2, 6, affine=False)(x) - b).abs().max().item() > 1e-2
