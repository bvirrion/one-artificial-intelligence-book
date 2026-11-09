"""Exercise: what a half-way stopping rule saves and what it wrongly stops, for a margin, on invented runs whose
projection errors are drawn from the eleven measured in s05."""
import numpy as np

lines = open("../outputs/s05_stop.txt").read().splitlines()[2:13]
errors = np.array([float(w[5]) - float(w[3]) for w in map(str.split, lines)])
rng = np.random.default_rng(0)
TARGET, N = 2.80, 100_000
final = rng.normal(TARGET + 0.02, 0.05, N)  # a team's runs: a little worse than the target on average
projected = final + rng.choice(errors, N)
print(f"{'margin':>7s}{'stopped':>9s}{'wrongly':>9s}{'compute saved':>15s}{'misses run whole':>18s}")
for margin in (0.0, 0.02, 0.034, 0.046, 0.08):
    stop = projected - margin > TARGET
    wrong = stop & (final <= TARGET)
    print(f"{margin:7.3f}{stop.mean():9.1%}{wrong.sum() / max(stop.sum(), 1):9.1%}{stop.mean() / 2:15.1%}"
          f"{((~stop) & (final > TARGET)).mean():18.1%}")
