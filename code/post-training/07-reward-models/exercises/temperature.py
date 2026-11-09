"""Exercise 4: one temperature fitted on the held-out pairs, then used on the later policy's pairs."""
import torch
from lab.rm_trials import chapter_pairs, chapter_rm, later_pairs

rm = chapter_rm(seed=2)


def diffs(pairs):
    prompts = [p[0] for p in pairs]
    d = rm.score(prompts, [p[1] for p in pairs]) - rm.score(prompts, [p[2] for p in pairs])
    return d, torch.tensor([float(p[3]) for p in pairs])


def nll(d, y, t):
    return torch.nn.functional.binary_cross_entropy_with_logits(d / t, y).item()


def ece(d, y, t, bins=10):
    p = torch.sigmoid((d / t).abs())
    right = ((d > 0).float() == y).float()
    edges = torch.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges, edges[1:], strict=False):
        sel = (p >= lo) & ((p < hi) | (hi == 1.0))
        if sel.any():
            total += sel.float().mean().item() * abs(p[sel].mean().item() - right[sel].mean().item())
    return total


held, later = diffs(chapter_pairs(seed=2)[1]), diffs(later_pairs(seed=2))
grid = [0.25 * k for k in range(1, 41)]
best = min(grid, key=lambda t: nll(*held, t))
print(f"temperature fitted on held-out pairs: {best:.2f}")
for name, (d, y) in (("held-out", held), ("later policy", later)):
    print(f"{name:<13} log loss {nll(d, y, 1.0):.3f} -> {nll(d, y, best):.3f}   "
          f"calibration error {ece(d, y, 1.0):.3f} -> {ece(d, y, best):.3f}")
t_later = min(grid, key=lambda t: nll(*later, t))
print(f"temperature that would fit the later policy's pairs: {t_later:.2f}")
