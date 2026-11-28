"""What XLA's CPU backend fused and what it left apart, read from the compiled HLO of three
functions: a linear layer with a bias and a GELU, a softmax over rows, and the two chained."""
import re

import jax
import jax.numpy as jnp
from xla import hlo


def layer(x, w, b):
    return jax.nn.gelu(x @ w + b)


def softmax(x):
    return jax.nn.softmax(x, axis=-1)


def both(x, w, b):
    return softmax(layer(x, w, b))


x, w, b = jnp.ones((256, 512)), jnp.ones((512, 512)), jnp.ones(512)
for f, args in ((layer, (x, w, b)), (softmax, (x,)), (both, (x, w, b))):
    text = hlo(jax.jit(f).lower(*args).compile())
    entry = text[text.index("ENTRY"):]
    ops = re.findall(r"= \S+ ([\w-]+)\(", entry)
    kept = [op for op in ops if op not in ("parameter", "constant", "bitcast", "tuple")]
    print(f"{f.__name__:8s}: {', '.join(kept)}")
    for kind, name in re.findall(r"fusion\(.*?kind=(\w+), calls=%(\S+)", entry):
        body = text[text.index(f"%{name} "):].split("\n}")[0]
        inner = sorted(set(re.findall(r"= \S+ ([\w-]+)\(", body)) - {"parameter", "constant"})
        print(f"    {kind} fusion of {', '.join(inner)}")
