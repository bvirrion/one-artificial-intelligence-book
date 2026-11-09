import time

import torch
import torch.nn.functional as F
from lab.accounting import flops, step_time
from lab.base_model import BASE, SMALL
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


rate = flops(SMALL, SMALL.block_size, 16)["total"] / step_ms(SMALL, 16)[0] / 1e6
print(f"laptop: rate from small, B=16: {rate:.2f} GFLOP/s")
configs = [("d=128 N=4 T=64 B=16", GPTConfig(528, 128, 4, 4, 64), 16),
           ("base: d=128 N=4 T=128 B=8", BASE, 8),
           ("d=192 N=4 T=96 B=16", GPTConfig(528, 192, 6, 4, 96), 16),
           ("d=256 N=6 T=128 B=16", GPTConfig(528, 256, 8, 6, 128), 16),
           ("d=384 N=6 T=256 B=8", GPTConfig(528, 384, 6, 6, 256), 8)]
print("configuration               predicted  measured  measured/predicted  (ms per step)")
for name, cfg, B in configs:
    predicted = 1000 * step_time(cfg, B, cfg.block_size, rate)
    measured = step_ms(cfg, B)[0]
    print(f"{name:27s} {predicted:9.0f} {measured:9.0f} {measured / predicted:12.2f}")
