"""Exercise 4: two grids of 16 settings against 16 random settings of the same space."""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from search import BASE, expected_max, final, pool  # noqa: E402

lrs = (1e-3, 3e-3, 1e-2, 3e-2)
narrow = [{**BASE, "lr": lr, "warmup": w} for lr in lrs for w in (0, 30, 100, 300)]
wide = [{**BASE, "lr": lr, "hidden": h, "batch": b, "warmup": w}
        for lr, h, b, w in itertools.product((1e-3, 1e-2), (32, 128), (16, 64), (0, 100))]
scores = [final(c) for c in pool(method=False)]
for name, grid in (("grid 4 lr x 4 warm-up", narrow), ("grid 2 x 2 x 2 x 2", wide)):
    best = max(grid, key=final)
    print(f"{name:<22} best {100 * final(best):.2f}, {len({c['lr'] for c in grid})} "
          f"learning rates tried; best lr {best['lr']}")
print(f"{'random, 16 settings':<22} expects {100 * expected_max(scores, 16):.2f}, "
      f"16 learning rates tried")
for name, grid in (("grid 4 lr x 4 warm-up", narrow), ("grid 2 x 2 x 2 x 2", wide)):
    below = sum(v < final(max(grid, key=final)) for v in scores) / len(scores)
    print(f"random searches of 16 that match or beat the {name}: {1 - below ** 16:.2f}")
top = sorted(pool(method=False), key=final, reverse=True)[:20]
print(f"the 20 best random settings: lr from {min(c['lr'] for c in top)} to "
      f"{max(c['lr'] for c in top)}")
