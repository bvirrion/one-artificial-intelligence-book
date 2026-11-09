"""The ladder's checks in lab/debug.py on tiny models, each bug of the chapter as a mutant that one check flags."""
import math
import warnings

import pytest
import torch
from lab.debug import expected_first_loss, grad_norms, overfit_one_batch, update_ratios
from torch import nn
from torch.nn import functional as F


class Net(nn.Module):
    def __init__(self, registered=True, detach=False, width=32, inputs=20, classes=10):
        super().__init__()
        self.inp = nn.Linear(inputs, width)
        blocks = [nn.Linear(width, width)]
        self.blocks = nn.ModuleList(blocks) if registered else blocks
        self.out = nn.Linear(width, classes)
        self.detach = detach

    def forward(self, x):
        h = torch.relu(self.inp(x))
        h = h.detach() if self.detach else h
        for block in self.blocks:
            h = torch.relu(block(h))
        return self.out(h)


def data(n=16, inputs=20, classes=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, inputs, generator=g), torch.randint(0, classes, (n,), generator=g)


def test_expected_first_loss_is_the_loss_of_zero_logits():
    _, y = data()
    assert expected_first_loss(10) == pytest.approx(math.log(10))
    assert F.cross_entropy(torch.zeros(16, 10), y).item() == pytest.approx(expected_first_loss(10))
    torch.manual_seed(0)
    x, y = data(64)
    assert abs(F.cross_entropy(Net()(x), y).item() - math.log(10)) < 0.5
    assert abs(F.cross_entropy(Net()(x * 255), y).item() - math.log(10)) > 0.5


def test_overfit_one_batch_reaches_zero_leaves_the_model_alone_and_flags_a_softmax_twice():
    torch.manual_seed(0)
    model, (x, y) = Net(), data()
    before = [p.clone() for p in model.parameters()]
    trace = overfit_one_batch(model, x, y, F.cross_entropy, steps=200, lr=1e-2)
    assert len(trace) == 200 and trace[-1] < 0.01
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    twice = overfit_one_batch(model, x, y, lambda out, t: F.cross_entropy(out.softmax(1), t), steps=200, lr=1e-2)
    floor = -math.log(math.e / (math.e + 9))
    assert round(floor, 4) == 1.4612 and min(twice) > floor - 1e-6


def test_grad_norms_find_a_detach_and_an_unregistered_layer():
    torch.manual_seed(0)
    x, y = data()
    for model in (Net(), Net(detach=True), Net(registered=False)):
        F.cross_entropy(model(x), y).backward()
        norms = grad_norms(model)
        if model.detach:
            assert norms["inp.weight"] == 0.0 and norms["blocks.0.weight"] > 0
        elif isinstance(model.blocks, nn.ModuleList):
            assert set(norms) == {"inp.weight", "inp.bias", "blocks.0.weight", "blocks.0.bias", "out.weight",
                                  "out.bias"}
            assert min(norms.values()) > 0
        else:
            assert "blocks.0.weight" not in norms and len(norms) == 4
            assert sum(p.numel() for p in model.parameters()) == 20 * 32 + 32 + 32 * 10 + 10


def test_update_ratios_are_exact_for_sgd_and_not_for_adam():
    for name, make in (("sgd", lambda p: torch.optim.SGD(p, lr=0.1)), ("adam", lambda p: torch.optim.Adam(p, lr=1e-3))):
        torch.manual_seed(0)
        model, (x, y) = nn.Linear(300, 10), data(64, inputs=300)
        opt = make(model.parameters())
        before = model.weight.detach().clone()
        F.cross_entropy(model(x), y).backward()
        predicted = update_ratios(model, opt.param_groups[0]["lr"])["weight"]
        opt.step()
        real = ((model.weight - before).norm() / before.norm()).item()
        if name == "sgd":
            assert real == pytest.approx(predicted, rel=1e-4)
        else:
            assert real == pytest.approx(1e-3 * math.sqrt(3 * 300), rel=0.1)
            assert real > 10 * predicted


def test_a_forgotten_zero_grad_accumulates_and_a_fresh_one_does_not():
    torch.manual_seed(0)
    model, (x, y) = Net(), data()
    F.cross_entropy(model(x), y).backward()
    first = model.out.weight.grad.clone()
    F.cross_entropy(model(x), y).backward()
    assert torch.allclose(model.out.weight.grad, 2 * first)
    model.zero_grad()
    F.cross_entropy(model(x), y).backward()
    assert torch.allclose(model.out.weight.grad, first)


def test_a_shape_mismatch_broadcasts_to_every_pair_and_warns():
    pred, target = torch.arange(4.0).unsqueeze(1), torch.tensor([0.0, 1.0, 2.0, 3.0])
    assert F.mse_loss(pred.squeeze(1), target).item() == 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        broadcast = F.mse_loss(pred, target).item()
    assert any("different to the input size" in str(w.message) for w in caught)
    assert broadcast == pytest.approx(((pred - target) ** 2).mean().item()) and broadcast == pytest.approx(2.5)
    mean = torch.full((4, 1), target.mean().item())
    at_mean = F.mse_loss(mean.squeeze(1), target).item()
    assert at_mean == pytest.approx(target.var(unbiased=False).item()) and at_mean < broadcast


def test_evaluation_in_training_mode_disagrees_with_itself():
    torch.manual_seed(0)
    model, (x, _) = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 10)), data(200)
    assert not torch.equal(model(x), model(x))
    model.eval()
    assert torch.equal(model(x), model(x))


def test_a_cosine_stepped_per_batch_comes_back_to_the_full_rate():
    opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    rates = []
    for _ in range(21):
        rates.append(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()
    assert rates[0] == pytest.approx(1e-3) and rates[10] == pytest.approx(0, abs=1e-12)
    assert rates[20] == pytest.approx(1e-3) and rates[5] == pytest.approx(5e-4)


def test_nearest_class_mean_matches_paired_labels_and_not_shuffled_ones():
    g = torch.Generator().manual_seed(0)
    centres = torch.randn(10, 50, generator=g) * 3
    labels = torch.randint(0, 10, (64,), generator=g)
    images = centres[labels] + torch.randn(64, 50, generator=g)
    means = torch.stack([images[labels == k].mean(0) for k in range(10)])
    nearest = torch.cdist(images, means).argmin(1)
    assert (nearest == labels).sum() > 60
    shuffled = labels[torch.randperm(64, generator=g)]
    assert (nearest == shuffled).sum() < 20


def test_backprop_charts_dependencies_and_a_mixing_view_is_caught():
    torch.manual_seed(0)
    images = torch.randn(8, 1, 4, 4, requires_grad=True)
    layer = nn.Linear(16, 3)
    for flatten, alone in ((lambda t: t.flatten(1), True), (lambda t: t.view(16, -1).t(), False)):
        images.grad = None
        out = layer(flatten(images))
        assert out.shape == (8, 3)
        out[0].sum().backward()
        reached = images.grad.flatten(1).abs().sum(1) > 0
        assert reached[0] and (reached[1:].sum() == 0) == alone
