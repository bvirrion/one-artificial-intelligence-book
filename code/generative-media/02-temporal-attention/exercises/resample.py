"""Exercise 8: the replacement method with resampling: noise back up and denoise again, r times a step."""
import math

import torch
from _steps import load

m = load("s10_first_frame")
model = m.load("scratch")


def replace_resampled(first, seed, steps=20, r=4):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(first), 8, 3, 16, 16, generator=g)
    ts = torch.linspace(1, 0, steps + 1).tolist()
    with torch.no_grad():
        for t, t_next in zip(ts[:-1], ts[1:], strict=True):
            for i in range(r):
                x[:, 0] = (1 - t) * first + t * torch.randn(first.shape, generator=g)
                x = x + (t_next - t) * model(x, torch.full((len(x),), t))
                if i < r - 1:  # back from t_next to t along the linear path, with fresh noise
                    c = (1 - t) / (1 - t_next)
                    x = c * x + math.sqrt(max(0.0, t ** 2 - (c * t_next) ** 2)) * torch.randn(
                        x.shape, generator=g)
    x[:, 0] = first
    return x.clamp(-1, 1)


for r in (1, 4):
    clips = replace_resampled(m.DATA[:, 0], seed=1, r=r)
    m.report(f"resampling r={r}", clips)
    print(f"{'':>15}  frame 0 to frame 1: {m.jump(clips):.2f} px")
