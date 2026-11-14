from statistics import mean, stdev

from evidence import flat
from scipy.stats import t

values = flat()
seeds = {d: [values[f"runs/w{d}-s{s}/digits"] for s in (1, 2, 3)] for d in (48, 64)}
floor = 0.78  # where the bad figure's axis starts
print("drawn badly: two bars of the mean, axis from 0.78, no seeds, no intervals")
for d, ys in seeds.items():
    print(f"  width {d}: mean {mean(ys):.3f}, bar {mean(ys) - floor:.3f} tall")
print(f"  width 48's bar is {(mean(seeds[48]) - floor) / (mean(seeds[64]) - floor):.1f} "
      "times width 64's")
print("drawn well: every seed, and the mean with a 95% interval over the three seeds")
halves = {}
for d, ys in seeds.items():
    halves[d] = half = t.ppf(0.975, len(ys) - 1) * stdev(ys) / len(ys) ** 0.5
    print(f"  width {d}: seeds " + " ".join(f"{y:.3f}" for y in ys)
          + f", mean {mean(ys):.3f} [{mean(ys) - half:.3f}, {mean(ys) + half:.3f}]")
inside = [abs(mean(seeds[a]) - mean(seeds[b])) < h for a, b, h in
          ((48, 64, halves[64]), (64, 48, halves[48]))]
print(f"  each mean inside the other's interval: {all(inside)}")
