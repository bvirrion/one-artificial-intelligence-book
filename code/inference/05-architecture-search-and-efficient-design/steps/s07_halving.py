import random

from lab.nas import space, trained

cfgs = space()
alive = random.Random(6).sample(cfgs, 16)
budget, spent = 0.125, 0.0
while True:
    results = trained(alive, budget=budget)
    spent += budget * len(alive)
    ranked = sorted(zip(alive, results, strict=True), key=lambda pair: pair[1]["loss"])
    print(f"{len(alive):2} candidates at budget {budget:5.3f}: best {ranked[0][1]['loss']:.4f}, "
          f"worst {ranked[-1][1]['loss']:.4f}; spent {spent:.2f} budgets")
    if budget == 1.0:
        break
    alive, budget = [cfg for cfg, _ in ranked[: len(alive) // 2]], budget * 2
cfg, r = ranked[0]
print(f"pick: d {cfg.d}, heads {cfg.heads}, layers {cfg.layers}, ff {cfg.ff_mult}: {r['loss']:.4f} "
      f"for {spent:.2f} budgets in all")
