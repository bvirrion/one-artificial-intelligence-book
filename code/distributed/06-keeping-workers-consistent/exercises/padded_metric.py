"""Weekend problem: the bias of a mean computed over a padded evaluation set, measured and from its formula."""
from pathlib import Path

import torch
from torch.utils.data import DistributedSampler

source = (Path(__file__).resolve().parents[1] / "steps" / "s08_padding.py").read_text(encoding="utf8")
space = {"__name__": "s08"}
exec(compile(source[: source.index("def evaluate")].replace("print(", "(lambda *a: None)("), "s08", "exec"), space)
loss = space["loss"]
n = len(loss)


def padded_mean(values, world, shuffle=False, seed=0):
    picked = [k for r in range(world)
              for k in DistributedSampler(range(len(values)), num_replicas=world, rank=r, shuffle=shuffle, seed=seed)]
    return values[picked].mean().item(), picked


print(f"the ten losses of s08: mean {loss.mean():.4f}")
print("   P   r   padded mean   measured bias   r/(n+r) (repeated mean - mean)")
for world in range(1, 9):
    r = (-n) % world
    measured, picked = padded_mean(loss, world)
    repeated = loss[[k for k in range(n) if picked.count(k) > 1]]  # the examples scored twice
    formula = r / (n + r) * (repeated.mean().item() - loss.mean().item()) if r else 0.0
    bias = measured - loss.mean().item() if r else 0.0  # no padding: the same examples, summed in another order
    print(f"{world:4d} {r:3d} {measured:13.4f} {bias:15.4f} {formula:15.4f}")

print("worst case at P = 4: the two repeats are the two largest losses")
worst = loss.sort(descending=True).values
bias, error = 2 / 12 * (worst[:2].mean() - loss.mean()), loss.std() / n ** 0.5
print(f"  bias {bias:.4f}; standard error of the mean of ten {error:.4f}")

torch.manual_seed(0)
big = torch.distributions.Gamma(2.0, 0.4).sample((10_000,))  # an invented set of 10,000 losses, mean 5
print("10,000 invented losses, shuffled sampler, seed 0:")
for world in (3, 7, 64, 1024):
    measured, _ = padded_mean(big, world, shuffle=True)
    print(f"  P = {world:5d}, r = {(-10_000) % world:4d}: bias {measured - big.mean().item():+.5f}, "
          f"standard error {big.std().item() / 100:.5f}")
