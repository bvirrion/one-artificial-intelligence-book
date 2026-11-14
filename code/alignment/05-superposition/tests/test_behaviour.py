"""What chapter 5 relies on, checked fast: the toy model's data, shapes, symmetries and loss, and
the context helper. The trained-model claims are `reference` tests."""
import runpy
import sys
from pathlib import Path

import pytest
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
import toy  # noqa: E402
from contexts import context  # noqa: E402


def run(step, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(STEPS))
    runpy.run_path(str(STEPS / f"{step}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_features_are_zero_with_the_sparsity_and_uniform_otherwise():
    x = toy.features(2, 20, 50_000, torch.tensor([0.0, 0.9]), torch.Generator().manual_seed(0))
    assert x.shape == (2, 50_000, 20) and x.min() >= 0 and x.max() <= 1
    assert abs((x[1] > 0).float().mean().item() - 0.1) < 0.005
    assert (x[0] > 0).float().mean().item() > 0.999
    assert abs(x[1][x[1] > 0].mean().item() - 0.5) < 0.01


def test_the_model_is_relu_of_wtw_x_plus_b():
    model = toy.Toy(instances=3, n=7, m=2, seed=4)
    with torch.no_grad():
        model.b.normal_()
    x = toy.features(3, 7, 5, 0.5, torch.Generator().manual_seed(1))
    W, b = model.W.detach(), model.b.detach()
    want = torch.relu(torch.einsum("imn,imk,ibk->ibn", W, W, x) + b[:, None])
    assert torch.allclose(model(x), want, atol=1e-6)
    lin = toy.Toy(instances=3, n=7, m=2, relu=False, seed=4)
    assert (lin(-x) < 0).any()


def test_each_instance_trains_on_its_own():
    a = toy.Toy(instances=2, n=5, m=2)
    loss = toy.train(a, torch.tensor([0.0, 0.9]), 1.0, steps=20, batch=64)
    b = toy.Toy(instances=2, n=5, m=2)
    with torch.no_grad():
        b.W[1].normal_()  # change instance 1 only
    loss_b = toy.train(b, torch.tensor([0.0, 0.9]), 1.0, steps=20, batch=64)
    assert loss.shape == (2,) and torch.allclose(loss[0], loss_b[0])


def test_a_rotation_of_the_hidden_space_changes_nothing_and_a_stretch_does():
    model = toy.Toy(instances=1, n=10, m=3, seed=2)
    x = toy.features(1, 10, 100, 0.5, torch.Generator().manual_seed(2))
    Q = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(5))).Q
    with torch.no_grad():
        before = model(x)
        W = model.W.clone()
        model.W.copy_(Q @ W)
        assert torch.allclose(model(x), before, atol=1e-5)
        model.W.copy_(torch.diag(torch.tensor([2.0, 1.0, 1.0])) @ W)
        assert not torch.allclose(model(x), before, atol=1e-3)


def test_dimensionalities_of_the_textbook_shapes():
    def dims(W):
        unit = W / W.norm(dim=0)
        return W.norm(dim=0) ** 2 / ((unit.T @ W) ** 2).sum(1)
    a = torch.deg2rad(torch.arange(5) * 72.0)
    assert torch.allclose(dims(torch.stack([a.cos(), a.sin()])), torch.full((5,), 0.4))
    assert torch.allclose(dims(torch.tensor([[1.0, -1.0]])), torch.full((2,), 0.5))
    assert torch.allclose(dims(torch.eye(3)), torch.ones(3))


def test_context_prints_the_text_before_and_the_token():
    class Tok:
        def decode(self, ids):
            return "".join(chr(97 + i) for i in ids)
    ids = torch.arange(20).reshape(2, 10)
    assert context(Tok(), ids, 13, before=2) == "'lm' ['n']"
    assert context(Tok(), ids, 0) == "'' ['a']"


def test_steps_one_and_two_run_untrained(monkeypatch, capsys):
    out = run("s01_features", monkeypatch, capsys)
    assert "share of features that are on: 0.100" in out
    out = run("s02_model", monkeypatch, capsys)
    assert "120 parameters" in out and "squeezed h: (1, 4, 5)" in out


@pytest.mark.reference
def test_superposition_needs_the_relu(monkeypatch, capsys):
    out = run("s10_linear", monkeypatch, capsys)
    assert "ReLU off: features stored at sparsity 0.000: 5, 0.900: 5, 0.990: 5, 0.999: 5" in out
