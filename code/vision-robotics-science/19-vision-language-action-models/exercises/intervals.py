"""Exercise 5: Wilson intervals for the seen and held-out success, and a two-proportion
test."""
import math
import sys

SEEN, N_SEEN, HELD, N_HELD = (float(a) for a in sys.argv[1:5]) if len(sys.argv) > 4 else \
    (150 / 240, 240, 51 / 80, 80)              # s05 and s06: 150 of 240, 51 of 80


def wilson(p, n, z=1.96):
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


for name, p, n in (("seen", SEEN, N_SEEN), ("held out", HELD, N_HELD)):
    lo, hi = wilson(p, n)
    print(f"{name:8s}: {p:.0%} of {n:.0f}, 95% interval {lo:.0%} to {hi:.0%}")
pooled = (SEEN * N_SEEN + HELD * N_HELD) / (N_SEEN + N_HELD)
z = (HELD - SEEN) / math.sqrt(pooled * (1 - pooled) * (1 / N_SEEN + 1 / N_HELD))
print(f"difference {HELD - SEEN:+.0%}, z = {z:.2f}")
