"""Weekend problem: does an exponential moving average still move in float32 at a decay of 0.9999?"""
import torch

for dtype in (torch.float32, torch.float64):
    ema = torch.tensor(1.0, dtype=dtype)
    weight = torch.tensor(1.0 + 1e-4, dtype=dtype)
    for _ in range(100_000):
        ema = 0.9999 * ema + 0.0001 * weight
    print(f"{dtype}: after 100000 steps towards {float(weight):.6f}, ema = {float(ema):.6f}")
