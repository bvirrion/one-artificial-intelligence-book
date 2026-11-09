"""Measured data for the first-calls chart: time of each of the first 20 calls of a jitted step.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load.
"""
import csv
import os
import platform
import time
from pathlib import Path

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def loss(params, x, y):
    return jnp.mean((params["w"] * x + params["b"] - y) ** 2)


@jax.jit
def sgd_step(params, x, y, lr):
    value, grads = jax.value_and_grad(loss)(params, x, y)
    return jax.tree.map(lambda p, g: p - lr * g, params, grads), value


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x = jnp.array([0.0, 1.0, 2.0, 3.0])
    y = jnp.array([1.0, 3.0, 5.0, 7.0])
    params = {"w": jnp.array(0.0), "b": jnp.array(0.0)}
    with (OUT / "measured_first_calls.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["call", "ms"])
        for i in range(1, 21):
            start = time.perf_counter()
            params, value = sgd_step(params, x, y, 0.05)
            value.block_until_ready()
            out.writerow([i, f"{(time.perf_counter() - start) * 1e3:.4f}"])
    (OUT / "measured_first_calls.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; jax {jax.__version__}\n",
        encoding="utf8")


if __name__ == "__main__":
    main()
