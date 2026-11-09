"""What the chapter claims, within tolerances, on small runs: this is what CI checks."""
import numpy as np
import pytest
import torch
from torch import nn
from torch.autograd import Function, gradcheck


def test_only_leaves_keep_grad():
    w = torch.tensor(3.0, requires_grad=True)
    h = w * 2
    (h * 5).backward()
    assert w.grad.item() == 10.0
    with pytest.warns(UserWarning):
        assert h.grad is None


def test_second_backward_crashes():
    w = torch.tensor(3.0, requires_grad=True)
    y = (w * w).exp()
    y.backward()
    with pytest.raises(RuntimeError, match="second time"):
        y.backward()


def test_version_counter_catches_a_saved_value():
    w, x = torch.tensor([1.0, 2.0], requires_grad=True), torch.tensor([3.0, 4.0])
    y = (w * x).sum()
    x.add_(1)
    with pytest.raises(RuntimeError, match="inplace"):
        y.backward()


def test_mutant_data_bypass_is_not_caught_and_is_wrong():
    w, x = torch.tensor([1.0, 2.0], requires_grad=True), torch.tensor([3.0, 4.0])
    y = (w * x).sum()
    x.data.add_(100.0)
    y.backward()
    assert x._version == 0 and w.grad.tolist() == [103.0, 104.0]


def untrained(net, x, y):
    net.zero_grad()
    nn.functional.cross_entropy(net(x), y).backward()
    return [n for n, p in net.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]


class Net(nn.Module):
    def __init__(self, stop):
        super().__init__()
        self.a, self.b, self.stop = nn.Linear(4, 4), nn.Linear(4, 3), stop

    def forward(self, x):
        h = torch.relu(self.a(x))
        return self.b(h.detach() if self.stop else h)


def test_trainable_audit_passes_a_good_net():
    torch.manual_seed(0)
    assert untrained(Net(False), torch.randn(16, 4), torch.randint(0, 3, (16,))) == []


def test_mutant_detach_is_caught_by_the_audit():
    torch.manual_seed(0)
    assert untrained(Net(True), torch.randn(16, 4), torch.randint(0, 3, (16,))) == ["a.weight", "a.bias"]


def test_mutant_zeroing_hook_is_caught_only_by_the_zero_check():
    torch.manual_seed(0)
    net = Net(False)
    net.a.weight.register_hook(lambda g: g * 0)
    x, y = torch.randn(16, 4), torch.randint(0, 3, (16,))
    assert untrained(net, x, y) == ["a.weight"] and net.a.weight.grad is not None


def test_removed_hook_stops():
    net = nn.Linear(2, 2)
    seen = []
    handle = net.register_forward_hook(lambda m, i, o: seen.append(o))
    net(torch.ones(1, 2))
    handle.remove()
    net(torch.ones(1, 2))
    assert len(seen) == 1


def test_hvp_is_a_times_v():
    a = torch.tensor([[3.0, 1.0], [1.0, 2.0]])
    w = torch.tensor([1.0, -1.0], requires_grad=True)
    v = torch.tensor([0.5, 2.0])
    g = torch.autograd.grad(0.5 * w @ a @ w, w, create_graph=True)[0]
    assert torch.allclose(torch.autograd.grad(g @ v, w)[0], a @ v)


class StraightThrough(Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, g):
        return g


def test_gradcheck_rejects_the_straight_through_estimator():
    x = torch.tensor([0.3, 1.7], dtype=torch.float64, requires_grad=True)
    assert gradcheck(StraightThrough.apply, (x,), raise_exception=False) is False


def graph_nodes(fn):
    seen, stack = set(), [fn]
    while stack:
        f = stack.pop()
        if f is not None and f not in seen:
            seen.add(f)
            stack.extend(g for g, _ in f.next_functions)
    return len(seen)


def test_mutant_keeping_the_tensor_grows_the_graph():
    net = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    total = 0.0
    for _ in range(50):
        total = total + net(x).sum()
    assert graph_nodes(total.grad_fn) > 50
    kept = 0.0
    for _ in range(50):
        kept = kept + net(x).sum().item()
    assert isinstance(kept, float) and np.isfinite(kept)


def test_no_grad_records_nothing():
    net = nn.Linear(4, 2)
    with torch.no_grad():
        assert net(torch.randn(2, 4)).grad_fn is None
