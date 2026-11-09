"""The chapter's functions on small inputs. Everything runs on scikit-learn's bundled digits
or on generated points, so nothing is downloaded; the lab cache is a temporary directory."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import s05_change  # noqa: E402
from s01_kernel import circle, init, kernel_by_hand, net  # noqa: E402
from s02_jacobian import jacobian, ntk  # noqa: E402
from s04_limit import limit  # noqa: E402
from s05_change import change, digits, table, train  # noqa: E402
from s07_standard import net_sp, ntk_sp, standard  # noqa: E402
from s08_rate import train_sp  # noqa: E402
from s09_linear import flat, linearised  # noqa: E402
from s10_regression import ntk2, predict  # noqa: E402
from s11_alpha import alignment, train_scaled  # noqa: E402
from torch.func import jacrev  # noqa: E402


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))


def gradient(p, point):
    q = {k: v.clone().requires_grad_() for k, v in p.items()}
    return torch.cat([g.flatten() for g in torch.autograd.grad(net(q, point[None])[0], list(q.values()))])


def test_init_net_and_circle():
    p = init(5, d=3, seed=2)
    assert p["w"].shape == (5, 3) and p["a"].shape == (5,) and p["w"].dtype == torch.float64
    assert torch.equal(p["w"], init(5, d=3, seed=2)["w"]) and not torch.equal(p["w"], init(5, d=3, seed=3)["w"])
    x = torch.randn(4, 3, generator=torch.Generator().manual_seed(0))
    by_hand = torch.stack([sum(p["a"][j] * max(0.0, (p["w"][j] @ xi).item() / math.sqrt(3)) for j in range(5))
                           for xi in x]) / math.sqrt(5)
    assert torch.allclose(net(p, x), by_hand)
    c = circle(6)
    assert torch.allclose((c**2).sum(1), torch.full((6,), 2.0)) and torch.allclose(c[0], torch.tensor([2**0.5, 0.0]))
    assert torch.allclose(torch.atan2(c[1, 1], c[1, 0]), torch.tensor(math.pi / 3))


def test_the_kernel_by_hand_is_the_dot_product_of_gradients():
    p, x = init(7), circle(4)
    k = kernel_by_hand(p, x)
    assert torch.allclose(k[1, 3], gradient(p, x[1]) @ gradient(p, x[3]))
    assert torch.equal(k, k.T)


def test_jacobian_in_blocks_is_one_call_and_ntk_agrees_with_both_other_ways():
    p, x = init(9), circle(70)
    j = jacrev(net)(p, x)
    whole = torch.cat([j[k].reshape(70, -1) for k in p], 1)
    assert torch.allclose(jacobian(p, x), whole)
    assert torch.allclose(ntk(p, x[:5]), kernel_by_hand(p, x[:5]))
    z = circle(11)
    assert torch.allclose(ntk(p, x, z), ntk2(p, x, z), atol=1e-12)
    q = init(13, d=64, seed=4)
    d, _ = digits(6)
    assert torch.allclose(ntk(q, d), ntk2(q, d, d), atol=1e-12)


def test_the_size_check_counts_the_result_and_one_call():
    p, x = init(1_000), circle(10)
    planned = (10 * 3_000 + 2 * 10 * 10 * 1_000) * 8
    with pytest.raises(MemoryError, match="over the cap"):
        jacobian(p, x, cap=planned - 1)
    assert jacobian(p, x, cap=planned).shape == (10, 3_000)
    blocks = (40 * 3_000 + 2 * 32 * 32 * 1_000) * 8
    with pytest.raises(MemoryError):
        jacobian(p, circle(40), cap=blocks - 1)
    assert jacobian(p, circle(40), cap=blocks).shape == (40, 3_000)


def test_the_limit_kernel():
    x = circle(9)
    k = limit(x)
    assert torch.allclose(k.diag(), torch.ones(9)) and torch.allclose(k, k.T)
    far = limit(x[:1], -x[:1])
    assert torch.allclose(far, torch.zeros(1, 1), atol=1e-12)
    right = limit(x[:1], torch.tensor([[0.0, 2**0.5]]))
    assert right.item() == pytest.approx(1 / (2 * math.pi))
    assert torch.allclose(ntk2(init(200_000, seed=1), x, x), k, atol=0.02)


def test_train_is_gradient_descent_on_half_the_mean_squared_error():
    p, x = init(6), circle(5)
    y = torch.linspace(-1, 1, 5)
    one = train(p, x, y, lr=0.3, steps=1)
    j = jacobian(p, x)
    step = flat(p) - 0.3 * j.T @ (net(p, x) - y) / 5
    assert torch.allclose(flat(one), step)
    assert torch.equal(flat(train(p, x, y, steps=0)), flat(p))


def test_change_is_the_relative_frobenius_change():
    p, x = init(8, seed=5), circle(6)
    y = torch.sin(torch.arange(6.0))
    before, after = ntk(p, x), ntk(train(p, x, y), x)
    assert change(8, x, y, 5) == pytest.approx(((after - before).norm() / before.norm()).item())


def test_table_is_kept_in_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(s05_change, "WIDTHS", (4, 8))
    monkeypatch.setattr(s05_change, "SEEDS", (0,))
    monkeypatch.setattr(s05_change, "train", lambda p, x, y: {k: v + 0.01 for k, v in p.items()})
    rows = table("circle")
    assert len(rows) == 2 and len(rows[0]) == 1 and len(list(tmp_path.glob("dl29-change-circle-*.json"))) == 1
    monkeypatch.setattr(s05_change, "change", lambda *a: pytest.fail("recomputed"))
    assert table("circle") == rows


def test_digits_are_scaled_and_labelled():
    x, y = digits(50)
    assert x.shape == (50, 64) and torch.allclose(x.norm(dim=1), torch.full((50,), 8.0))
    assert set(y.tolist()) == {-1.0, 1.0}
    tx, ty = digits(397, test=True)
    assert tx.shape == (397, 64) and not torch.equal(tx[:50], x)
    from lab.images import load_digits  # noqa: PLC0415
    labels = load_digits()[1][:50]
    assert torch.equal(y, torch.where(labels >= 5, 1.0, -1.0).double())


def test_the_standard_parameterisation_is_the_same_function_with_another_kernel():
    p, x = init(10), circle(6)
    q = standard(p)
    assert torch.allclose(net(p, x), net_sp(q, x))
    h = x @ q["w"].T
    closed = torch.relu(h) @ torch.relu(h).T + ((h > 0).double() * q["a"] ** 2) @ (h > 0).double().T * (x @ x.T)
    assert torch.allclose(ntk_sp(q, x), closed)
    assert not torch.allclose(ntk_sp(q, x), ntk(p, x))


def test_train_sp_steps_and_returns_the_loss():
    import s08_rate  # noqa: PLC0415
    q = standard(init(12))
    x, y = s08_rate.x, s08_rate.y
    assert train_sp(q, 0.1, steps=0) == pytest.approx(0.5 * ((net_sp(q, x) - y) ** 2).mean().item())
    j = jacrev(net_sp)(q, x)
    g = torch.cat([j[k].reshape(len(x), -1) for k in q], 1).T @ (net_sp(q, x) - y) / len(x)
    stepped = {"w": q["w"] - 0.1 * g[:24].reshape(12, 2), "a": q["a"] - 0.1 * g[24:]}
    assert train_sp(q, 0.1, steps=1) == pytest.approx(0.5 * ((net_sp(stepped, x) - y) ** 2).mean().item())


def test_linearised_is_the_taylor_model_trained_the_same_way():
    import s09_linear  # noqa: PLC0415
    p = init(5)
    assert torch.allclose(linearised(p, steps=0), net(p, s09_linear.grid))
    j, jg = jacobian(p, s09_linear.x), jacobian(p, s09_linear.grid)
    delta = -0.5 * j.T @ (net(p, s09_linear.x) - s09_linear.y) / 30
    assert torch.allclose(linearised(p, lr=0.5, steps=1), net(p, s09_linear.grid) + jg @ delta)
    assert flat(p).shape == (15,) and torch.equal(flat(p)[:10], p["w"].flatten())


def test_predict_is_gradient_descent_in_function_space():
    g = torch.Generator().manual_seed(3)
    a = torch.randn(9, 6, generator=g)
    k_all = a @ a.T
    k, k_test = k_all[:6, :6] + 0.1 * torch.eye(6), k_all[6:, :6]
    f0, f0_test, y = torch.randn(6, generator=g), torch.randn(3, generator=g), torch.randn(6, generator=g)
    f, f_test = f0.clone(), f0_test.clone()
    for _ in range(7):
        f, f_test = f - 0.2 * k @ (f - y) / 6, f_test - 0.2 * k_test @ (f - y) / 6
    assert torch.allclose(predict(k, k_test, f0, f0_test, y, lr=0.2, steps=7), f_test)
    assert torch.allclose(predict(k, k, f0, f0, y, lr=0.2, steps=7), f)


def test_train_scaled_divides_the_loss_and_stops_at_the_target(monkeypatch):
    import s11_alpha  # noqa: PLC0415
    x, y = circle(6), torch.sin(torch.arange(6.0))
    monkeypatch.setattr(s11_alpha, "x", x)
    monkeypatch.setattr(s11_alpha, "y", y)
    p = init(16, seed=1)
    q, steps = train_scaled(p, 4.0, lr=0.5, target=0.05)
    assert 0.5 * ((4.0 * (net(q, x) - net(p, x)) - y) ** 2).mean() <= 0.05
    assert steps >= 1 and train_scaled(p, 4.0, lr=0.5, target=0.05)[1] == steps
    one, count = train_scaled(p, 4.0, lr=0.5, target=0.0, cap=1)
    j = jacobian(p, x)
    step = flat(p) - 0.5 * j.T @ (-y) / (6 * 4.0)
    assert count == 1 and torch.allclose(flat(one), step)
    assert torch.equal(flat(train_scaled(p, 4.0, lr=0.5, target=0.05)[0]), flat(q))


def test_alignment(monkeypatch):
    import s11_alpha  # noqa: PLC0415
    y = torch.tensor([1.0, -1.0, 1.0, 1.0])
    monkeypatch.setattr(s11_alpha, "y", y)
    assert alignment(torch.outer(y, y)) == pytest.approx(1.0)
    assert alignment(torch.eye(4)) == pytest.approx(0.5)
    assert alignment(3.0 * torch.eye(4)) == pytest.approx(0.5)
