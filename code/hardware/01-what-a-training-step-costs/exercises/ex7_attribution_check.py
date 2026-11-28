"""Exercise 7: a check of the attribution itself. Slow the GELU down on purpose (computed four times, the result
kept from the last) and see whether the step grows by what the profiler's GELU class grows."""
import torch.nn.functional as F
from common import make_step
from lab.base_model import SMALL
from lab.timing import interleave, profile_table, ratio_interval
from torch import nn


class SlowGELU(nn.Module):
    """GELU computed four times, three of them thrown away: the same output, about four times the GELU work."""

    def forward(self, u):
        for _ in range(3):
            F.gelu(u)
        return F.gelu(u)


def gelu_ms(rows):
    return sum(r["self_s"] for r in rows if r["name"] in ("aten::gelu", "aten::gelu_backward")) / 10 * 1e3


steps, losses, gelu = {}, {}, {}
for name in ("plain", "slow"):
    model, step, _, _ = make_step(SMALL, 16, 64)
    if name == "slow":
        for block in model.blocks:
            block.feed_forward[1] = SlowGELU()
    losses[name] = step().item()
    gelu[name] = gelu_ms(profile_table(step, steps=10, warmup=3))
    steps[name] = step
runs = interleave(steps, rounds=9, repeat=5, warmup=3)  # a 1 ms change is near the noise: compare in turns
for name in steps:
    print(f"{name} GELU: step {runs[name].median * 1e3:5.2f} ms, profiler's GELU {gelu[name]:5.2f} ms, "
          f"first loss {losses[name]:.4f}")
ratio, lo, hi = ratio_interval(runs["plain"], runs["slow"])
print(f"slow / plain step: {ratio:.3f} [{lo:.3f}, {hi:.3f}]")
