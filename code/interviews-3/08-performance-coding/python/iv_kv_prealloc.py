import torch


class KVCache:
    """Keys and values for every layer, allocated once at the maximum length:
    (layers, batch, heads, max_len, d). Appending writes in place, so the
    memory never moves and decoding allocates nothing per step."""

    def __init__(self, layers, batch, heads, max_len, d, dtype=torch.float32):
        shape = (layers, batch, heads, max_len, d)
        self.k = torch.zeros(shape, dtype=dtype)
        self.v = torch.zeros(shape, dtype=dtype)
        self.len = 0

    def append(self, layer, k, v):
        """k, v: (batch, heads, t, d) for this step. Returns this layer's keys
        and values so far, as views; the length advances after the last layer."""
        end = self.len + k.shape[2]
        if end > self.k.shape[3]:
            raise ValueError("cache full")
        self.k[layer, :, :, self.len:end] = k
        self.v[layer, :, :, self.len:end] = v
        if layer == self.k.shape[0] - 1:
            self.len = end
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]
