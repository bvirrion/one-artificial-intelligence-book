"""Exercise 5: successive halving that keeps a quarter at each rung: 16 candidates at 1/16, 4 at 1/4, 1 at 1."""
import random

from lab.nas import space, trained

alive = random.Random(6).sample(space(), 16)  # the same 16 as s07
budget, spent = 1 / 16, 0.0
while True:
    results = trained(alive, budget=budget)
    spent += budget * len(alive)
    ranked = sorted(zip(alive, results, strict=True), key=lambda pair: pair[1]["loss"])
    print(f"{len(alive):2} candidates at budget {budget:.4f}: best {ranked[0][1]['loss']:.4f}; spent {spent:.2f}")
    if len(alive) == 1:
        break
    alive, budget = [cfg for cfg, _ in ranked[: len(alive) // 4]], budget * 4
cfg = ranked[0][0]
print(f"pick: d {cfg.d}, heads {cfg.heads}, layers {cfg.layers}, ff {cfg.ff_mult}")
