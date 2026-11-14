"""Exercise 5: how many test questions a lift of one, two or five points of MRR needs, from the
interval s05 prints for fused CROSS minus BM25 on the 190 test questions."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import items_for_power, mde, z_for  # noqa: E402

N, LOW, HIGH = 190, -0.041, 0.048  # s05: fused - BM25 0.004 [-0.041, 0.048]
se = (HIGH - LOW) / (2 * z_for(0.95))  # the half-width is 1.96 standard errors
sd = se * math.sqrt(N)  # of one question's difference, document clusters included
print(f"standard error {se:.4f}, spread of one question's difference {sd:.3f}")
print(f"smallest lift 190 questions detect (power 0.8): {mde(sd, N):.3f}")
for delta in (0.01, 0.02, 0.05):
    print(f"questions to detect {delta:.2f} with power 0.8: {items_for_power(sd, delta):,}")
