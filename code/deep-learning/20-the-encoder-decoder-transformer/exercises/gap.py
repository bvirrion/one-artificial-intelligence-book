"""Weekend problem: the free-running gap, measured against the independence estimate."""
import torch
from tf_steps import sweep, trained

names = sweep()
PAD, test = names["PAD"], names["test"]
source, target = test
real = target[:, 1:] != PAD
lengths = real.sum(1)  # target words, </s> included
for steps in (250, 300):
    model, _ = trained(names, steps=steps)
    with torch.no_grad():
        forced = model(source, target[:, :-1]).argmax(-1) == target[:, 1:]
        free = names["greedy"](model, source)[:, 1:] == target[:, 1:]
    p = (forced & real).sum() / real.sum()
    wrong = (~forced & real).sum(1)  # wrong top scores per sentence, teacher-forced
    right = (wrong == 0).float()
    print(f"after {steps} steps: p {p:.3f}; sentences right {right.mean():.3f}; mean of p^T"
          f" {(p ** lengths).mean():.3f}; p^(mean T) {p ** lengths.float().mean():.3f};"
          f" mean T {lengths.float().mean():.2f}")
    for low, high in ((4, 8), (9, 12), (13, 19)):
        group = (lengths >= low) & (lengths <= high)
        print(f"  T {low:2d}-{high:2d}: {group.sum().item():3d} sentences, right {right[group].mean():.3f},"
              f" p^T {(p ** lengths[group]).mean():.3f}")
    per_position = [(forced[:, t] & real[:, t]).sum() / real[:, t].sum() for t in range(18) if real[:, t].sum() >= 50]
    print("  teacher-forced accuracy by position:", " ".join(f"{a:.2f}" for a in per_position))
    some = wrong > 0
    expected = (1 - p) * lengths[some] / (1 - p ** lengths[some])
    print(f"  wrong words per wrong sentence: {wrong[some].float().mean():.2f};"
          f" if errors were independent {expected.mean():.2f}")
    first = torch.where(real & ~free, torch.arange(18), 99).min(1).values
    after = torch.arange(18) > first[:, None]
    share = (free & real & after).sum() / (real & after).sum()
    print(f"  running free, right words after the first error: {share:.3f}")
