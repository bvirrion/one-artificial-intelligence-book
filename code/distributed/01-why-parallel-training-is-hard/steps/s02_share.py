import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split

STEPS, WARMUP, BATCH, BLOCK, WIDTH = 40, 5, 128, 32, 128
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def ms(seconds):
    return sorted(seconds)[len(seconds) // 2] * 1000


torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
g = torch.Generator().manual_seed(2)
times = {"data": [], "forward+backward": [], "optimiser": [], "step": []}
for step in range(WARMUP + STEPS):
    t0 = time.perf_counter()
    x, y = global_batch(train_data, g, 1, BATCH, BLOCK, 0)
    t1 = time.perf_counter()
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    t2 = time.perf_counter()
    opt.step()
    t3 = time.perf_counter()
    if step >= WARMUP:
        for name, dt in zip(times, (t1 - t0, t2 - t1, t3 - t2, t3 - t0), strict=True):
            times[name].append(dt)
print(f"parameters {sum(p.numel() for p in model.parameters()):,}, global batch {BATCH} windows of {BLOCK}")
step = ms(times["step"])
for name, values in times.items():
    print(f"{name:>17} {ms(values):7.2f} ms  {100 * ms(values) / step:5.1f} %")
divisible = ms(times["forward+backward"]) / step
for world in (2, 4, 8):
    print(f"if only forward+backward divides by {world}: speedup {1 / (1 - divisible + divisible / world):.2f}")
