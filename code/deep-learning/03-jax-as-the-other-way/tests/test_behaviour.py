"""What the chapter claims, within tolerances, on small runs: this is what CI checks."""
import os

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from torch import nn  # noqa: E402


def loss(params, x, y):
    return jnp.mean((params["w"] * x + params["b"] - y) ** 2)


X = jnp.array([0.0, 1.0, 2.0, 3.0])
Y = jnp.array([1.0, 3.0, 5.0, 7.0])
P0 = {"w": jnp.array(0.0), "b": jnp.array(0.0)}


def test_grad_values_and_structure():
    g = jax.grad(loss)(P0, X, Y)
    assert set(g) == {"w", "b"} and float(g["w"]) == -17.0 and float(g["b"]) == -8.0


def test_at_set_leaves_the_original():
    x = jnp.zeros(3)
    y = x.at[0].set(9.0)
    assert float(x[0]) == 0.0 and float(y[0]) == 9.0
    with pytest.raises(TypeError, match="immutable"):
        x[0] = 1.0


def traced_calls(transform, shapes):
    count = [0]

    def f(x):
        count[0] += 1
        return jnp.sum(x)

    g = transform(f)
    for s in shapes:
        g(jnp.zeros(s))
    return count[0]


def test_jit_traces_per_shape():
    assert traced_calls(jax.jit, [(8,), (8,), (16,), (8,), (16,)]) == 2


def test_mutant_without_jit_runs_python_every_call():
    assert traced_calls(lambda f: f, [(8,), (8,), (16,), (8,), (16,)]) == 5


def test_global_is_baked_in_and_an_argument_is_not():
    rate = [0.1]
    baked = jax.jit(lambda w: w - rate[0])
    passed = jax.jit(lambda w, lr: w - lr)
    one = jnp.array(1.0)
    first = float(baked(one)), float(passed(one, 0.1))
    rate[0] = 0.0
    assert float(baked(one)) == first[0]
    assert float(passed(one, 0.0)) == 1.0
    assert float(baked(jnp.ones(2))[0]) == 1.0


def test_tracer_if_raises_and_where_works():
    with pytest.raises(jax.errors.TracerBoolConversionError):
        jax.jit(lambda x: x if x > 0 else 0.0)(jnp.array(1.0))
    assert float(jax.jit(lambda x: jnp.where(x > 0, x, 0.0))(jnp.array(-2.0))) == 0.0


def loss_one(p, x, y):
    return (p["w"] @ x + p["b"] - y) ** 2


def test_vmap_mean_is_the_batch_gradient_and_has_no_loop():
    rng = np.random.default_rng(0)
    x, y = jnp.array(rng.normal(size=(64, 8)), jnp.float32), jnp.array(rng.normal(size=64), jnp.float32)
    p = {"w": jnp.ones(8) * 0.1, "b": jnp.array(0.5)}
    per = jax.vmap(jax.grad(loss_one), in_axes=(None, 0, 0))
    g = per(p, x, y)
    assert g["w"].shape == (64, 8)
    batch = jax.grad(lambda q: jnp.mean(jax.vmap(loss_one, in_axes=(None, 0, 0))(q, x, y)))(p)
    assert jnp.allclose(g["w"].mean(axis=0), batch["w"], atol=1e-5)
    text = str(jax.make_jaxpr(per)(p, x, y))
    assert "while" not in text and "scan" not in text


def test_mutant_vmap_on_the_weights_is_a_different_answer():
    p = {"w": jnp.ones(8) * 0.1, "b": jnp.array(0.5)}
    with pytest.raises(ValueError):
        jax.vmap(jax.grad(loss_one), in_axes=(0, 0, 0))(p, jnp.zeros((64, 8)), jnp.zeros(64))


def test_key_reuse_and_split():
    key = jax.random.key(0)
    a = jax.random.bernoulli(key, 0.5, (64,))
    assert jnp.array_equal(a, jax.random.bernoulli(key, 0.5, (64,)))
    k1, k2 = jax.random.split(key)
    assert not jnp.array_equal(jax.random.bernoulli(k1, 0.5, (64,)), jax.random.bernoulli(k2, 0.5, (64,)))


DIG = load_digits()
DX, DY = (DIG.data / 16.0).astype(np.float32), DIG.target


def start():
    rng = np.random.default_rng(0)
    return {"w1": rng.normal(scale=1 / 8, size=(64, 16)).astype(np.float32), "b1": np.zeros(16, np.float32),
            "w2": rng.normal(scale=1 / 4, size=(16, 10)).astype(np.float32), "b2": np.zeros(10, np.float32)}


def loss_jax(p, x, y):
    logits = jnp.maximum(x @ p["w1"] + p["b1"], 0.0) @ p["w2"] + p["b2"]
    return -jnp.mean(jax.nn.log_softmax(logits)[jnp.arange(len(y)), y])


step_jax = jax.jit(lambda p, x, y: jax.tree.map(lambda a, g: a - 0.2 * g, p, jax.grad(loss_jax)(p, x, y)))


def ports_gap(weight_decay):
    torch.set_num_threads(1)
    p_jax = {k: jnp.array(v) for k, v in start().items()}
    p = {k: nn.Parameter(torch.from_numpy(v.copy())) for k, v in start().items()}
    opt = torch.optim.SGD(p.values(), lr=0.2, weight_decay=weight_decay)
    rng = np.random.default_rng(1)
    for _ in range(60):
        i = rng.integers(0, len(DX), 32)
        p_jax = step_jax(p_jax, DX[i], DY[i])
        logits = torch.relu(torch.from_numpy(DX[i]) @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]
        loss_t = nn.functional.cross_entropy(logits, torch.from_numpy(DY[i]))
        opt.zero_grad()
        loss_t.backward()
        opt.step()
    return max(float(np.abs(np.array(p_jax[k]) - p[k].detach().numpy()).max()) for k in p)


def test_ports_agree_within_rounding():
    assert ports_gap(0.0) < 3e-6


def test_mutant_weight_decay_is_outside_the_tolerance():
    assert ports_gap(1e-4) > 3e-6
