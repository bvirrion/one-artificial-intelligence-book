"""Two ports of one MLP. What gap does rounding alone give? What gap does each bug give?

Each run is 500 steps from one set of weights, with one list of batches.
"""
import jax
import jax.numpy as jnp
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

DIGITS = load_digits()
X, Y = (DIGITS.data / 16.0).astype(np.float32), DIGITS.target


def start(seed, dtype=np.float32):
    rng = np.random.default_rng(seed)
    return {"w1": rng.normal(scale=1 / 8, size=(64, 32)).astype(dtype), "b1": np.zeros(32, dtype),
            "w2": rng.normal(scale=1 / np.sqrt(32), size=(32, 10)).astype(dtype), "b2": np.zeros(10, dtype)}


def loss_jax(p, x, y):
    logits = jnp.maximum(x @ p["w1"] + p["b1"], 0.0) @ p["w2"] + p["b2"]
    log_probs = logits - jax.scipy.special.logsumexp(logits, axis=1, keepdims=True)
    return -jnp.mean(log_probs[jnp.arange(len(y)), y])


@jax.jit
def step_jax(p, x, y, lr):
    value, g = jax.value_and_grad(loss_jax)(p, x, y)
    return jax.tree.map(lambda a, b: a - lr * b, p, g), value


def run_jax(seed, steps, lr=0.2, dtype=np.float32):
    p = {k: jnp.array(v, dtype=dtype) for k, v in start(seed, dtype).items()}
    rng = np.random.default_rng(seed + 100)
    data = X.astype(dtype)
    for _ in range(steps):
        i = rng.integers(0, len(X), 64)
        p, _ = step_jax(p, data[i], Y[i], lr)
    return p


def run_torch(seed, steps, lr=0.2, bug=None, dtype=torch.float32):
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    p = {k: nn.Parameter(torch.from_numpy(v.copy())) for k, v in start(seed, np_dtype).items()}
    opt = torch.optim.SGD(p.values(), lr=lr, weight_decay=1e-5 if bug == "weight decay 1e-5" else 0.0,
                          momentum=0.0)
    rng = np.random.default_rng(seed + 100)
    bx, by = torch.from_numpy(X.astype(np_dtype)), torch.from_numpy(Y)
    for s in range(steps):
        i = rng.integers(0, len(X), 64)
        if bug == "one batch dropped" and s == 250:
            continue
        logits = torch.relu(bx[i] @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]
        if bug == "log(softmax + 1e-6)":
            loss = nn.functional.nll_loss(torch.log(torch.softmax(logits, dim=1) + 1e-6), by[i])
        elif bug == "label smoothing 1e-4":
            loss = nn.functional.cross_entropy(logits, by[i], label_smoothing=1e-4)
        else:
            loss = nn.functional.cross_entropy(logits, by[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().numpy() for k, v in p.items()}


def gap(a, b):
    return max(float(np.abs(np.array(a[k], dtype=np.float64) - np.array(b[k], dtype=np.float64)).max()) for k in a)


def main():
    print("rounding alone: float32 jax against float32 torch")
    worst = {}
    for steps in (100, 500, 2000):
        gaps = [gap(run_jax(s, steps), run_torch(s, steps)) for s in range(5)]
        worst[steps] = max(gaps)
        print(f"  {steps:4d} steps, 5 seeds: largest weight gap {max(gaps):.2e}, median {np.median(gaps):.2e}")
    print("rounding alone: float32 torch against float64 torch, 500 steps")
    gaps = [gap(run_torch(s, 500), run_torch(s, 500, dtype=torch.float64)) for s in range(5)]
    print(f"  largest {max(gaps):.2e}, median {np.median(gaps):.2e}")
    tolerance = 10 * worst[500]
    print(f"tolerance, ten times the largest gap at 500 steps: {tolerance:.1e}")
    print("bugs in the torch port, 500 steps, seed 0")
    ref = run_jax(0, 500)
    for bug in ("weight decay 1e-5", "label smoothing 1e-4", "log(softmax + 1e-6)", "one batch dropped"):
        g = gap(ref, run_torch(0, 500, bug=bug))
        print(f"  {bug:24s} gap {g:.2e}  {g / tolerance:9.1f} tolerances")
    lr_gap = gap(ref, run_torch(0, 500, lr=0.2 * (1 + 1e-5)))
    print(f"  {'lr 0.2 * (1 + 1e-5)':24s} gap {lr_gap:.2e}  {lr_gap / tolerance:9.1f} tolerances")
    weights = run_torch(0, 500)
    print("largest weight at step 500", round(max(float(np.abs(v).max()) for v in weights.values()), 2))
    largest = max(np.abs(v).max() for v in weights.values())
    print("float32 spacing at that weight", float(np.spacing(np.float32(largest))))
    jax.config.update("jax_enable_x64", True)
    print("both ports in float64, 500 steps, seed 0")
    ref = run_jax(0, 500, dtype=np.float64)
    print(f"  {'clean':24s} gap {gap(ref, run_torch(0, 500, dtype=torch.float64)):.2e}")
    for bug in ("log(softmax + 1e-6)", "weight decay 1e-5"):
        print(f"  {bug:24s} gap {gap(ref, run_torch(0, 500, bug=bug, dtype=torch.float64)):.2e}")
    lr_gap = gap(ref, run_torch(0, 500, lr=0.2 * (1 + 1e-5), dtype=torch.float64))
    print(f"  {'lr 0.2 * (1 + 1e-5)':24s} gap {lr_gap:.2e}")


if __name__ == "__main__":
    main()
