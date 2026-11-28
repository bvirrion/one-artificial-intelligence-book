"""What chapter 16's steps claim that holds with this JAX on any CPU: the jaxpr and the fusion
of the opening function, the bytes the fusion saves, a static list refused, donation
deleting the old array, weak types following the array, and precision ignored on CPU."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from xla import X, cost, gelu_sum, hlo  # noqa: E402


def test_one_fusion_fewer_bytes():
    assert len(jax.make_jaxpr(gelu_sum)(X).eqns) == 9
    compiled = jax.jit(gelu_sum).lower(X).compile()
    assert hlo(compiled).count(" fusion(") == 1 and "kind=kLoop" in hlo(compiled)
    assert abs(cost(compiled)["bytes"] / 2**20 - 12.01) < 0.01
    assert jnp.allclose(compiled(X), gelu_sum(X))


def test_static_and_donation():
    from s09_static import layer
    with pytest.raises(ValueError, match="Non-hashable static arguments"):
        jax.jit(layer, static_argnums=1)(jnp.ones(3), ["train"])
    w = jnp.ones(16)
    jax.jit(lambda w: w * 2, donate_argnums=0)(w)
    assert w.is_deleted()
    with pytest.raises(RuntimeError, match="deleted"):
        w.sum()


def test_weak_types():
    x = jnp.ones(4, jnp.bfloat16)
    assert (x * 2.0).dtype == jnp.bfloat16
    assert (x * jnp.float32(2.0)).dtype == jnp.float32


def test_precision_ignored_on_cpu():
    a = jax.random.normal(jax.random.key(0), (64, 64))
    lo = jnp.dot(a, a, precision=jax.lax.Precision.DEFAULT)
    hi = jnp.dot(a, a, precision=jax.lax.Precision.HIGHEST)
    assert jnp.array_equal(lo, hi)
