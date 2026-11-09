import sys
from pathlib import Path

import torch
from lab.gpt import GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from attn import build  # noqa: E402


def reach(layers, window, T=32):
    """How far back a change of input moves the last output, in an untrained model."""
    torch.manual_seed(0)
    model = build(GPTConfig(64, 32, 2, layers, T), groups=2, window=window)
    ids = torch.randint(64, (1, T), generator=torch.Generator().manual_seed(1))
    base = model(ids)[0, -1]
    moved = []
    for j in range(T):
        changed = ids.clone()
        changed[0, j] = (changed[0, j] + 1) % 64
        if (model(changed)[0, -1] - base).abs().max() > 0:
            moved.append(T - 1 - j)
    return max(moved)


for layers in (1, 2, 3):
    for window in (3, 4):
        got, formula = reach(layers, window), layers * (window - 1)
        print(f"N = {layers}, w = {window}: reaches {got} back; N (w - 1) = {formula}")
