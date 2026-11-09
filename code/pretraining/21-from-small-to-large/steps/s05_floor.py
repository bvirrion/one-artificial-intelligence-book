import numpy as np
from lab.scaling import CHANGES, LADDER, effect_table

SEEDS = {"G1": (1, 2), "G3": (1, 2), "G4": (1,)}
table = effect_table(CHANGES, LADDER, SEEDS)
noise = {}
for size in ("G1", "G3"):  # two paired seeds: the difference of their effects measures one seed's noise
    gaps = {name: row[size][0] - row[size][1] for name, row in table.items()}
    calm = np.array([g for name, g in gaps.items() if name != "tied head"])  # the tied head's seeds disagree most
    noise[size] = float(np.sqrt(np.mean(calm**2) / 2))
    print(f"{size}: one seed's effect is noisy by {noise[size]:.4f}; the tied head's two seeds differ by "
          f"{abs(gaps['tied head']):.4f}")
noise["G4"] = noise["G3"]  # one seed at G4, so G3's noise stands in for it
print(f"{'change':17s}" + "".join(f"{p.name:>12s}" for p in LADDER) + "   (effect / its noise)")
for name, row in table.items():
    z = [np.mean(row[p.name]) / (noise[p.name] / np.sqrt(len(row[p.name]))) for p in LADDER]
    print(f"{name:17s}" + "".join(f"{v:+12.1f}" for v in z))
