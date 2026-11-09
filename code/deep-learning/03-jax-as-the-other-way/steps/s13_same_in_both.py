import jax
import jax.numpy as jnp
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn


def init_params(seed, hidden=32):
    rng = np.random.default_rng(seed)
    return {
        "w1": rng.normal(scale=1 / np.sqrt(64), size=(64, hidden)).astype(np.float32),
        "b1": np.zeros(hidden, dtype=np.float32),
        "w2": rng.normal(scale=1 / np.sqrt(hidden), size=(hidden, 10)).astype(np.float32),
        "b2": np.zeros(10, dtype=np.float32),
    }


def loss_jax(p, x, y):
    logits = jnp.maximum(x @ p["w1"] + p["b1"], 0.0) @ p["w2"] + p["b2"]
    log_probs = logits - jax.scipy.special.logsumexp(logits, axis=1, keepdims=True)
    return -jnp.mean(log_probs[jnp.arange(len(y)), y])


@jax.jit
def step_jax(p, x, y, lr):
    value, grads = jax.value_and_grad(loss_jax)(p, x, y)
    return jax.tree.map(lambda a, g: a - lr * g, p, grads), value, grads


class Mlp(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.w1 = nn.Parameter(torch.from_numpy(p["w1"].copy()))
        self.b1 = nn.Parameter(torch.from_numpy(p["b1"].copy()))
        self.w2 = nn.Parameter(torch.from_numpy(p["w2"].copy()))
        self.b2 = nn.Parameter(torch.from_numpy(p["b2"].copy()))

    def forward(self, x):
        return torch.relu(x @ self.w1 + self.b1) @ self.w2 + self.b2


digits = load_digits()
X, Y = (digits.data / 16.0).astype(np.float32), digits.target
start = init_params(0)
p_jax = {k: jnp.array(v) for k, v in start.items()}
model = Mlp(start)
opt = torch.optim.SGD(model.parameters(), lr=0.2)
rng = np.random.default_rng(2)
for s in range(501):
    idx = rng.integers(0, len(X), 64)
    p_jax, v_jax, g_jax = step_jax(p_jax, X[idx], Y[idx], 0.2)
    v_torch = nn.functional.cross_entropy(model(torch.from_numpy(X[idx])), torch.from_numpy(Y[idx]))
    opt.zero_grad()
    v_torch.backward()
    g_gap = max(abs(np.array(g_jax[k]) - getattr(model, k).grad.numpy()).max() for k in start)
    opt.step()
    if s in (0, 1, 10, 100, 500):
        w_gap = max(abs(np.array(p_jax[k]) - getattr(model, k).detach().numpy()).max() for k in start)
        print(f"step {s:3d}  loss jax {float(v_jax):.6f} torch {v_torch.item():.6f}", end="  ")
        print(f"grad gap {g_gap:.1e}  weight gap {w_gap:.1e}")
