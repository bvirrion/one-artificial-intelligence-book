"""A mode flag passed with static_argnames: one compiled program per mode,
each with the Python branch already taken. Then a list as a static argument: JAX
hashes static values to find their program, and a list has no hash."""
import textwrap

import jax
import jax.numpy as jnp
from xla import hlo


def layer(x, mode):
    if mode == "train":                         # a Python branch: needs mode's value
        return jax.nn.gelu(x) * 0.9
    return jax.nn.gelu(x)


step = jax.jit(layer, static_argnames="mode")
x = jnp.ones((4, 8))
for mode in ("train", "eval", "train"):
    step(x, mode=mode)
print(f"programs compiled for 3 calls: {step._cache_size()}")
for mode in ("train", "eval"):
    text = hlo(step.lower(x, mode=mode).compile())
    print(f"{mode:5s}: {text.count(' multiply(')} multiplies in its HLO")
try:
    jax.jit(layer, static_argnums=1)(x, ["train"])
except ValueError as err:
    print(textwrap.fill(f"ValueError: {err}", 84, subsequent_indent="  "))
