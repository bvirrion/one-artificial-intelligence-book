"""A StableHLO module parsed with the MLIR bindings that ship inside jaxlib: its operations
walked one by one, each with its dialect, its name and the types of its results."""
import collections

import jax
import jax.numpy as jnp
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir


def gelu_sum(x):
    return jax.nn.gelu(x).sum()


TEXT = jax.jit(gelu_sum).lower(jnp.ones((4, 4))).as_text()

if __name__ == "__main__":
    with jax_mlir.make_ir_context():
        module = ir.Module.parse(TEXT)                  # text -> in-memory IR, verified
        func = module.body.operations[0]
        print(f"module holds {len(module.body.operations)} op: {func.operation.name}"
              f" @{func.attributes['sym_name'].value}")
        dialects = collections.Counter()
        for op in func.regions[0].blocks[0].operations:
            dialect, name = op.operation.name.split(".", 1)
            dialects[dialect] += 1
            types = ", ".join(str(r.type) for r in op.results) or "-"
            print(f"  {dialect:9s} {name:16s} -> {types}")
        print("by dialect:", dict(dialects))
