import time

import torch
import torch.nn.functional as F
from lab.accounting import flops
from lab.base_model import SMALL
from lab.gpt import GPT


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


B = 16
forward = flops(SMALL, SMALL.block_size, B)["total"]
print(f"forward FLOPs per step of small, B={B}: {forward:,}")
for trial in range(5):
    median, low, high = step_ms(SMALL, B)
    print(f"laptop, trial {trial}: {median:.1f} ms per step (fastest {low:.1f}, slowest {high:.1f}), "
          f"{forward / median / 1e6:.2f} GFLOP/s")
