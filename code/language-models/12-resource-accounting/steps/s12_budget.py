import time

import torch
import torch.nn.functional as F
from lab.accounting import flops, memory_bytes, parameters, step_time
from lab.base_model import BASE
from lab.gpt import GPT, GPTConfig


def step_ms(cfg, B, steps=10):
    """Median milliseconds of a whole training step (forward, loss, backward, AdamW) after two warm-up steps."""
    torch.manual_seed(0)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(cfg.vocab_size, (B, cfg.block_size))
    times = []
    for i in range(steps + 2):
        start = time.perf_counter()
        loss = F.cross_entropy(model(x).flatten(0, 1), x.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i >= 2:
            times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[steps // 2], min(times), max(times)


budget, B, T, steps = 20 * 60, 8, 128, 11_000
rate = flops(BASE, T, B)["total"] / step_ms(BASE, B)[0] / 1e6
print(f"laptop: rate on the base configuration {rate:.1f} GFLOP/s; budget {budget // 60} minutes, {steps:,} steps of "
      f"{B} x {T} tokens")
print("    d  heads  N   parameters  minutes for the steps  memory MiB")
for d, N in [(96, 4), (128, 4), (160, 4), (128, 6), (192, 4), (256, 4)]:
    cfg = GPTConfig(528, d, d // 32, N, T)
    minutes = steps * step_time(cfg, B, T, rate) / 60
    mib = memory_bytes(cfg, B, T)["total"] / 2**20
    print(f"{d:5d} {d // 32:6d} {N:2d} {parameters(cfg)['total']:12,} {minutes:22.1f} {mib:11.0f}")
print(f"steps of the base configuration in {budget // 60} minutes: {budget / step_time(BASE, B, T, rate):,.0f}")
