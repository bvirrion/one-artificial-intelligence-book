"""Exercise 8: the two largest sizes of the first budget, whose runs are mostly warmup, with shorter warmups."""
from dataclasses import replace

from lab.scaling import GRIDS, run_point

for point in GRIDS["budget"][-2:]:
    print(f"{point.name} on {point.tokens:,} tokens, {point.steps} updates:", end="")
    for warmup in (None, 50, 20):
        r = run_point(replace(point, warmup=warmup))
        print(f"  warmup {r['config']['warmup']} {r['held_out']:.4f}", end="")
    print()
