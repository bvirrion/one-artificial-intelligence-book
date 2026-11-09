"""Exercise 7: a second seed at G4 for the two changes whose sign flipped, about ten minutes cold."""
from dataclasses import replace

from lab.scaling import CHANGES, LADDER, run_change, run_point

g4 = LADDER[-1]
for name in ("tied head", "feed-forward x8"):
    model, recipe = CHANGES[name]
    effects = [run_change(recipe(replace(g4, seed=s)), model)["held_out"] - run_point(replace(g4, seed=s))["held_out"]
               for s in (1, 2)]
    print(f"{name:16s} G4 seeds 1 and 2: {effects[0]:+.4f}, {effects[1]:+.4f}; mean {sum(effects) / 2:+.4f}")
