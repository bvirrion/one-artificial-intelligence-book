import numpy as np
from iv_causal_offset import causal_mask
from scipy.special import erf


def layer_norm(x, w, b, eps=1e-5):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def block_forward(x, sd, prefix, heads):
    """One pre-normalised block of lab.gpt in NumPy, from its state_dict. x: (T, d).
    A linear layer stores weight (out, in), so it computes x @ W.T."""
    W = {k[len(prefix) :]: v.double().numpy() for k, v in sd.items()
         if k.startswith(prefix)}
    T, d = x.shape
    h = layer_norm(x, W["norm1.weight"], W["norm1.bias"])
    q, k, v = (h @ W[f"attention.{n}.weight"].T for n in ("query", "key", "value"))
    q, k, v = (t.reshape(T, heads, -1).transpose(1, 0, 2) for t in (q, k, v))
    s = q @ k.transpose(0, 2, 1) / np.sqrt(d // heads)
    s = np.where(causal_mask(T, T), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    a = (p / p.sum(-1, keepdims=True) @ v).transpose(1, 0, 2).reshape(T, d)
    x = x + a @ W["attention.out.weight"].T
    h = layer_norm(x, W["norm2.weight"], W["norm2.bias"])
    u = h @ W["feed_forward.0.weight"].T + W["feed_forward.0.bias"]
    u = 0.5 * u * (1 + erf(u / np.sqrt(2)))  # exact GELU, as nn.GELU()
    return x + u @ W["feed_forward.2.weight"].T + W["feed_forward.2.bias"]
