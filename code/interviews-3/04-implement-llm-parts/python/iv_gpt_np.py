import numpy as np
from iv_block_np import layer_norm
from iv_causal_offset import causal_mask
from scipy.special import erf


class NumpyGPT:
    """lab.gpt's forward pass in NumPy, float64, with a KV cache per layer."""

    def __init__(self, model):
        self.W = {k: v.double().numpy() for k, v in model.state_dict().items()}
        self.cfg, self.t = model.cfg, 0
        self.K = [np.zeros((model.cfg.heads, 0, model.cfg.head_d))] * model.cfg.layers
        self.V = list(self.K)

    def step(self, ids):
        """Logits of the last of the new tokens ids, placed after the cached ones."""
        W, h, n = self.W, self.cfg.heads, len(ids)
        x = W["token.weight"][ids] + W["position.weight"][self.t : self.t + n]
        for i in range(self.cfg.layers):
            P = f"blocks.{i}."
            a = layer_norm(x, W[P + "norm1.weight"], W[P + "norm1.bias"])
            q, k, v = (np.stack(np.split(a @ W[f"{P}attention.{m}.weight"].T, h, -1))
                       for m in ("query", "key", "value"))  # each (h, n, d_h)
            self.K[i] = np.concatenate([self.K[i], k], 1)
            self.V[i] = np.concatenate([self.V[i], v], 1)
            s = q @ self.K[i].transpose(0, 2, 1) / np.sqrt(q.shape[-1])
            s = np.where(causal_mask(n, self.t + n), s, -np.inf)
            p = np.exp(s - s.max(-1, keepdims=True))
            o = np.concatenate(list(p / p.sum(-1, keepdims=True) @ self.V[i]), -1)
            x = x + o @ W[P + "attention.out.weight"].T
            u = layer_norm(x, W[P + "norm2.weight"], W[P + "norm2.bias"])
            u = u @ W[P + "feed_forward.0.weight"].T + W[P + "feed_forward.0.bias"]
            u = 0.5 * u * (1 + erf(u / np.sqrt(2)))
            x = x + u @ W[P + "feed_forward.2.weight"].T + W[P + "feed_forward.2.bias"]
        self.t += n
        return layer_norm(x[-1], W["norm.weight"], W["norm.bias"]) @ W["head.weight"].T
