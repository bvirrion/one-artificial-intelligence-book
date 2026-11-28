"""An update step, w - 0.1 * g on 4 MiB of weights, compiled with and
without donating w: XLA's memory analysis, the output written into the donated buffer,
and the old array, which JAX has deleted, read again."""
import textwrap

import jax
import jax.numpy as jnp


def update(w, g):
    return w - 0.1 * g


w, g = jnp.ones(1 << 20), jnp.full(1 << 20, 0.5)           # 4 MiB each
for name, jitted in (("kept", jax.jit(update)),
                     ("donated", jax.jit(update, donate_argnums=0))):
    m = jitted.lower(w, g).compile().memory_analysis()
    print(f"{name:7s}: arguments {m.argument_size_in_bytes >> 20} MiB,"
          f" output {m.output_size_in_bytes >> 20} MiB,"
          f" aliased {m.alias_size_in_bytes >> 20} MiB")
step = jax.jit(update, donate_argnums=0)
before = w.unsafe_buffer_pointer()
w2 = step(w, g)
same = w2.unsafe_buffer_pointer() == before
print(f"same buffer: {same}; w deleted: {w.is_deleted()}")
try:
    print(w.sum())
except RuntimeError as err:
    print(textwrap.fill(f"RuntimeError: {err}", 84, subsequent_indent="  "))
