import time

import jax
import jax.numpy as jnp
import numpy as np
import torch
from torch import nn

N = 512
rng = np.random.default_rng(0)
x = rng.random((N, 64), dtype=np.float32)
y = rng.integers(0, 10, N)


def loss_jax(p, x, y):
    logits = jnp.maximum(x @ p["w1"], 0.0) @ p["w2"]
    return -jnp.mean(jax.nn.log_softmax(logits)[jnp.arange(N), y])


@jax.jit
def step_jax(p, x, y):
    return jax.tree.map(lambda a, g: a - 0.01 * g, p, jax.grad(loss_jax)(p, x, y))


p = {"w1": jnp.array(rng.normal(size=(64, 256)), dtype=jnp.float32),
     "w2": jnp.array(rng.normal(size=(256, 10)), dtype=jnp.float32)}
step_jax(p, x, y)["w1"].block_until_ready()
model = nn.Sequential(nn.Linear(64, 256, bias=False), nn.ReLU(), nn.Linear(256, 10, bias=False))
opt = torch.optim.SGD(model.parameters(), lr=0.01)
tx, ty = torch.from_numpy(x), torch.from_numpy(y)


def torch_step():
    loss = nn.functional.cross_entropy(model(tx), ty)
    opt.zero_grad()
    loss.backward()
    opt.step()


for label, fn in (("jax, jit", lambda: step_jax(p, x, y)["w1"].block_until_ready()), ("torch", torch_step),
                  ("jax, jit", lambda: step_jax(p, x, y)["w1"].block_until_ready()), ("torch", torch_step)):
    start = time.perf_counter()
    for _ in range(300):
        fn()
    print(f"{label:9s} {(time.perf_counter() - start) / 300 * 1e6:7.0f} us per step")
