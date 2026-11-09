"""Exercise 6: a third seed of G3 with and without the tied head, about two minutes cold."""
from dataclasses import replace

from lab.scaling import LADDER, run_change, run_point

g3 = LADDER[1]
for s in (1, 2, 3):
    plain, tied = run_point(replace(g3, seed=s)), run_change(replace(g3, seed=s), {"tie": True})
    print(f"seed {s}: plain {plain['held_out']:.4f}, tied {tied['held_out']:.4f}, effect "
          f"{tied['held_out'] - plain['held_out']:+.4f}; tied training loss of the last tenth {tied['train']:.4f}")
