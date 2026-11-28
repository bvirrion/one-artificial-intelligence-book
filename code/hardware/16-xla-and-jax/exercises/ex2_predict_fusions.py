"""Three functions, predicted before running: how many fusions XLA's CPU backend makes for
each, and which operations stay outside them."""
import common  # noqa: F401
import jax
import jax.numpy as jnp
from xla import hlo


def scaled_sum(x):
    return (x * 2.0 + 1.0).sum()


def sum_and_max(x):
    return (x * 2.0).sum() + x.max()


def normalise(x):
    return x / x.sum(axis=-1, keepdims=True)


x = jnp.ones((512, 512))
for f in (scaled_sum, sum_and_max, normalise):
    text = hlo(jax.jit(f).lower(x).compile())
    entry = text[text.index("ENTRY"):]
    ops = [line.split("= ")[1].split("(")[0].split()[-1] for line in entry.splitlines()[1:]
           if "= " in line]
    ops = [op for op in ops if op not in ("parameter", "constant", "bitcast")]
    print(f"{f.__name__:11s}: {entry.count(' fusion(')} fusion; entry runs {', '.join(ops)}")
