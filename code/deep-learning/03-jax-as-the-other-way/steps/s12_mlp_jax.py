import jax
import jax.numpy as jnp
import numpy as np
from sklearn.datasets import load_digits


def init_params(seed, hidden=32):
    rng = np.random.default_rng(seed)
    scale = 1 / np.sqrt(64)
    return {
        "w1": jnp.array(rng.normal(scale=scale, size=(64, hidden)), dtype=jnp.float32),
        "b1": jnp.zeros(hidden, dtype=jnp.float32),
        "w2": jnp.array(rng.normal(scale=1 / np.sqrt(hidden), size=(hidden, 10)), dtype=jnp.float32),
        "b2": jnp.zeros(10, dtype=jnp.float32),
    }


def forward(p, x):
    h = jnp.maximum(x @ p["w1"] + p["b1"], 0.0)
    return h @ p["w2"] + p["b2"]


def loss(p, x, y):
    logits = forward(p, x)
    log_probs = logits - jax.scipy.special.logsumexp(logits, axis=1, keepdims=True)
    return -jnp.mean(log_probs[jnp.arange(len(y)), y])


@jax.jit
def step(p, x, y, lr):
    value, grads = jax.value_and_grad(loss)(p, x, y)
    return jax.tree.map(lambda a, g: a - lr * g, p, grads), value


digits = load_digits()
X, Y = (digits.data / 16.0).astype(np.float32), digits.target
order = np.random.default_rng(1).permutation(len(X))
train, test = order[:1400], order[1400:]

params = init_params(0)
rng = np.random.default_rng(2)
for s in range(1501):
    idx = rng.integers(0, len(train), 64)
    params, value = step(params, X[train[idx]], Y[train[idx]], 0.2)
    if s % 500 == 0:
        print(f"step {s:4d}  batch loss {value:.4f}")
pred = jnp.argmax(forward(params, X[test]), axis=1)
print(f"test accuracy {float(jnp.mean(pred == Y[test])):.3f}")
