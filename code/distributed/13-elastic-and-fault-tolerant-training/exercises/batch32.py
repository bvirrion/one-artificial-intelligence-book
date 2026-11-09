"""Exercise 5: what lab.ddp.global_batch draws when a global batch of 32 meets three workers."""
import torch
from lab.ddp import global_batch

data = torch.arange(10_000)
for world in (4, 3):
    per_rank = 32 // world
    g = torch.Generator().manual_seed(2)
    x, _ = global_batch(data, g, world, per_rank, 32, 0)
    after = torch.randint(10_000, (1,), generator=g).item()  # the next number the generator gives: the stream moved
    print(f"{world} workers, {per_rank} each: {world * per_rank} sequences a step;"
          f" rank 0 starts at {x[:3, 0].tolist()}; the generator's next draw {after}")
