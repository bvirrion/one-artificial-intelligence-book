"""What chapter 16's steps share: the GELU-then-sum of the chapter's opening, and the compiled
HLO printed without the metadata (source paths, line numbers) that XLA attaches to every op."""
import re

import jax
import jax.numpy as jnp


def gelu_sum(x):
    return jax.nn.gelu(x).sum()


def hlo(compiled):
    """The optimised HLO of a compiled function, each op's metadata and backend config cut."""
    text = compiled.as_text()
    text = re.sub(r", metadata=\{[^}]*\}", "", text)
    return re.sub(r", backend_config=\{.*?\}(?=\s*$)", "", text, flags=re.M)


def cost(compiled):
    """XLA's own cost analysis of a compiled function: flops and bytes accessed."""
    c = compiled.cost_analysis()
    c = c[0] if isinstance(c, list) else c
    return {"flops": c.get("flops", 0.0), "bytes": c.get("bytes accessed", 0.0),
            "transcendentals": c.get("transcendentals", 0.0)}


X = jnp.ones((1024, 1024), jnp.float32)
