"""Exercise 5: one head of windowed attention computed token by token from a rolling buffer of w keys and values,
against the same head computed at once with band_mask."""
import torch
from lab.modern import band_mask


def at_once(q, k, v, window):
    scores = (q @ k.T / q.shape[-1] ** 0.5).masked_fill(band_mask(len(q), window), float("-inf"))
    return scores.softmax(-1) @ v


def rolling(q, k, v, window):
    """Slot t % window holds token t; a slot not yet written is skipped."""
    keys, values = torch.zeros(window, k.shape[1]), torch.zeros(window, v.shape[1])
    written = torch.zeros(window, dtype=torch.bool)
    out = []
    for t in range(len(q)):
        keys[t % window], values[t % window], written[t % window] = k[t], v[t], True
        scores = (keys @ q[t] / q.shape[-1] ** 0.5).masked_fill(~written, float("-inf"))
        out.append(scores.softmax(-1) @ values)
    return torch.stack(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 20, 8).unbind(0)
    for window in (1, 4, 7, 20):
        gap = (rolling(q, k, v, window) - at_once(q, k, v, window)).abs().max().item()
        print(f"window {window:2d}: buffer of {window:2d} rows, largest difference {gap:.1e}")
