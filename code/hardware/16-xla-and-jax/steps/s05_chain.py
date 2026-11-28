"""Eight elementwise operations: compiled by jax.jit, and run op by op as an eager framework
would, each operation its own compiled call. The fusions in the compiled HLO and the bytes
each way, then the time at three sizes; on this laptop, one core, rounds interleaved."""
import jax
import jax.numpy as jnp
from lab.timing import interleave, ratio_interval
from xla import cost, hlo

OPS = [lambda x: x * 1.01, lambda x: x + 0.5, jnp.sin, lambda x: x * x,
       jnp.tanh, lambda x: x - 0.25, jnp.exp, lambda x: x * 0.5]


def chain(x):
    for op in OPS:
        x = op(x)
    return x


one_by_one = [jax.jit(op) for op in OPS]


def eager(x):
    for op in one_by_one:
        x = op(x)
    return x


for n, rounds, repeat in ((1_000, 9, 200), (1_000_000, 9, 10), (16_000_000, 7, 3)):
    x = jnp.linspace(-1.0, 1.0, n, dtype=jnp.float32)
    compiled = jax.jit(chain).lower(x).compile()
    fused = cost(compiled)["bytes"]
    alone = sum(cost(op.lower(x).compile())["bytes"] for op in one_by_one)
    assert jnp.allclose(compiled(x), eager(x))
    runs = interleave({"op by op": lambda x=x: eager(x).block_until_ready(),
                       "jit": lambda x=x, c=compiled: c(x).block_until_ready()},
                      rounds=rounds, repeat=repeat)
    r, lo, hi = ratio_interval(runs["jit"], runs["op by op"])
    fusions = hlo(compiled).count(" fusion(")
    print(f"{n:,d} floats: {fusions} fusion, {alone / 2**20:.2f} MiB op by op against"
          f" {fused / 2**20:.2f} MiB, {alone / fused:.1f} times fewer bytes")
    print(f"    op by op {runs['op by op'].median * 1e3:8.3f} ms, jit"
          f" {runs['jit'].median * 1e3:7.3f} ms: op by op / jit {r:5.2f} [{lo:.2f}, {hi:.2f}]")
