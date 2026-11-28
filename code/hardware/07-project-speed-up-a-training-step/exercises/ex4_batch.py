"""The baseline step at batch sizes 4 to 64 sequences of 64 tokens: step time, time per token,
and a straight line t = a + b * B fitted to the five times. What a larger batch amortises."""
import common  # noqa: F401
import torch
from lab.corpus import batch
from lab.timing import measure
from project import DATA, Setup, T

setup, sizes, times = Setup(), (4, 8, 16, 32, 64), []
for b in sizes:
    x, y = batch(DATA, T, b, torch.Generator().manual_seed(0))
    times.append(measure(lambda x=x, y=y: setup.step(x, y), repeat=20, warmup=3).median)
    t = times[-1]
    print(f"B = {b:2d}: step {t * 1e3:6.1f} ms, {t / (b * T) * 1e6:5.2f} us a token")
design = torch.tensor([[1.0, b] for b in sizes], dtype=torch.float64)
target = torch.tensor(times, dtype=torch.float64)[:, None]
intercept, slope = torch.linalg.lstsq(design, target).solution[:, 0]
print(f"fit: {intercept * 1e3:.2f} ms + {slope * 1e3:.3f} ms per sequence")
