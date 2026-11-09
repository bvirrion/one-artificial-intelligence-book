"""The chapter's Adam, initialisation and acceptance test on the digits, with the mutants it must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch
from lab import micro
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F

STEP = (Path(__file__).resolve().parents[1] / "steps" / "s09_acceptance.py").read_text(encoding="utf8")
PARTS = {"__name__": "test"}
exec(compile(STEP[:STEP.index("\n\ntrain_x")], "s09_head", "exec"), PARTS)  # noqa: S102
exec(compile(STEP[STEP.index("class Rearranged"):STEP.index("\nRULES = ")], "s09_rules", "exec"), PARTS)  # noqa: S102
Adam, kaiming_ = PARTS["Adam"], PARTS["kaiming_"]
RULES = {"as written": Adam, "rearranged": PARTS["Rearranged"], "eps inside": PARTS["EpsInside"],
         "no bias correction": PARTS["NoBiasCorrection"], "eps 1e-6": lambda p: Adam(p, eps=1e-6)}


def lockstep(make, dtype=torch.float64, steps=30, seed=0):
    """The digits MLP in both frameworks from PyTorch's weights -> both loss sequences."""
    x, y, _, _ = load_digits()
    x, y = x.flatten(1)[:256].double(), y[:256]
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
    model = micro.Sequential(micro.Linear(64, 32), micro.ReLU(), micro.Linear(32, 10))
    model.load_state_dict({k: v.double().numpy() for k, v in net.state_dict().items()})
    net = net.to(dtype)
    ours, theirs = make(model.parameters()), torch.optim.Adam(net.parameters(), lr=1e-3)
    a, b = [], []
    for step in range(steps):
        batch = np.arange(step * 32, step * 32 + 32) % 256
        loss = micro.cross_entropy(model(micro.Tensor(x[batch].numpy())), y[batch].numpy())
        ours.zero_grad()
        loss.backward()
        ours.step()
        a.append(float(loss.data))
        reference = F.cross_entropy(net(x[batch].to(dtype)), y[batch])
        theirs.zero_grad()
        reference.backward()
        theirs.step()
        b.append(reference.item())
    return np.array(a), np.array(b)


@pytest.mark.parametrize("rule", RULES)
def test_the_acceptance_test_passes_correct_rules_and_fails_every_mutant(rule):
    a, b = lockstep(RULES[rule])
    gap = np.abs(a / b - 1).max()
    assert (gap < 1e-12) == (rule in ("as written", "rearranged")), (rule, gap)


def test_float32_parts_from_float64_at_the_rounding_level():
    a, b = lockstep(Adam, dtype=torch.float32)
    gap = np.abs(a / b - 1)
    assert 1e-9 < gap[0] < 1e-5 and gap.max() > 1e-12


def test_adam_matches_torch_on_a_quadratic():
    rng = np.random.default_rng(0)
    start = rng.normal(size=(4, 3))
    ours, theirs = micro.Parameter(start.copy()), torch.tensor(start, requires_grad=True)
    a, b = Adam([ours], lr=0.05), torch.optim.Adam([theirs], lr=0.05)
    for _ in range(50):
        ours.grad = 2 * ours.data
        a.step()
        b.zero_grad()
        (theirs**2).sum().backward()
        b.step()
    assert np.abs(ours.data - theirs.detach().numpy()).max() < 1e-14


def test_kaiming_has_the_variance_of_its_formula_and_a_zero_bias():
    layer = micro.Linear(400, 300)
    kaiming_(layer, np.random.default_rng(0))
    assert layer.weight.data.std() == pytest.approx(np.sqrt(2 / 400), rel=0.02)
    assert not layer.bias.data.any()


def test_micro_needs_its_own_seed_for_a_reproducible_layer():
    micro.manual_seed(3)
    first = micro.Linear(5, 4).weight.data
    micro.Linear(5, 4)
    later = micro.Linear(5, 4).weight.data
    micro.manual_seed(3)
    assert np.array_equal(micro.Linear(5, 4).weight.data, first) and not np.array_equal(later, first)


def test_a_torch_batch_crashes_micro_until_it_is_wrapped():
    model = micro.Sequential(micro.Linear(4, 3))
    batch = torch.rand(2, 4)
    with pytest.raises(TypeError, match="unsupported operand type"):
        model(batch)
    assert model(micro.Tensor(batch)).data.dtype == np.float64


def test_torch_and_micro_name_their_layers_alike():
    net = nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 2))
    model = micro.Sequential(micro.Linear(6, 5), micro.ReLU(), micro.Linear(5, 2))
    assert list(net.state_dict()) == [name for name, _ in model.named_parameters()]
