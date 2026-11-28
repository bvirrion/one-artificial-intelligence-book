"""An SGD step on a small two-layer model's parameters, a dict of four arrays: compiled with
the parameters donated, XLA aliases every one of them, and the step's memory drops."""
import common  # noqa: F401
import jax
import jax.numpy as jnp


def loss(params, x, y):
    h = jax.nn.relu(x @ params["w1"] + params["b1"])
    return ((h @ params["w2"] + params["b2"] - y) ** 2).mean()


def sgd(params, x, y):
    grads = jax.grad(loss)(params, x, y)
    return jax.tree.map(lambda p, g: p - 0.01 * g, params, grads)


k = jax.random.split(jax.random.key(0), 3)
params = {"w1": jax.random.normal(k[0], (512, 1024)), "b1": jnp.zeros(1024),
          "w2": jax.random.normal(k[1], (1024, 256)), "b2": jnp.zeros(256)}
x, y = jax.random.normal(k[2], (64, 512)), jnp.zeros((64, 256))
size = sum(p.nbytes for p in params.values())
print(f"parameters: {size / 2**20:.2f} MiB in {len(params)} arrays")
for name, step in (("kept", jax.jit(sgd)), ("donated", jax.jit(sgd, donate_argnums=0))):
    m = step.lower(params, x, y).compile().memory_analysis()
    peak = m.argument_size_in_bytes + m.output_size_in_bytes - m.alias_size_in_bytes
    print(f"{name:7s}: aliased {m.alias_size_in_bytes / 2**20:.2f} MiB,"
          f" arguments + outputs - aliased {peak / 2**20:.2f} MiB,"
          f" temporaries {m.temp_size_in_bytes / 2**20:.2f} MiB")
