"""Exercise 3: three numbers for Gopher's training compute, from two reports of one organisation
and from the 6PD rule."""
from common import step

s = step("s02_estimate.py")
g = next(r for r in s["rows"] if r["model"] == "Gopher")
c = next(r for r in s["rows"] if r["model"] == "Chinchilla")
six = s["six_pd"](g["parameters"], g["tokens"])
print(f"Gopher report {g['stated_flop']:.3g}; Chinchilla report on Gopher {c['stated_flop']:.3g}; 6PD {six:.3g}")
print(f"ratios to 6PD: {g['stated_flop'] / six:.3f} and {c['stated_flop'] / six:.3f}")
