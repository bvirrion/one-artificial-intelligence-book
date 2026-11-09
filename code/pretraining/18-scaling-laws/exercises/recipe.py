"""Exercise 4: is the grid's recipe a fair one at every size? Three peaks at the shortest length for the smallest
and the largest model, and three warmups for G4 at 1,048,576 tokens. Each run is cached like the grid's."""
from lab.scaling import GridPoint, run_point

for name, peaks in (("G1", (4e-3, 8e-3, 1.6e-2)), ("G5", (2e-3, 4e-3, 8e-3))):
    point = GridPoint.tier(name, 2**18)
    found = {peak: run_point(GridPoint.tier(name, 2**18, peak=peak))["held_out"] for peak in peaks}
    print(f"{name} at {point.tokens:,} tokens, grid peak {point.config().peak:g}: "
          + ", ".join(f"peak {p:g} {v:.4f}" for p, v in found.items()))
found = {w: run_point(GridPoint.tier("G4", 2**20, warmup=w))["held_out"] for w in (51, 100, 205)}
print("G4 at 1,048,576 tokens: " + ", ".join(f"warmup {w} {v:.4f}" for w, v in found.items()))
