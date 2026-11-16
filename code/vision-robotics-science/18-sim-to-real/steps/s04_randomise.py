"""Dynamics randomisation: every training episode draws its rod, joint, delay and noise from
ranges that cover what we expect of the robot; five training seeds of each policy."""
import pair
import sac
from randomise import ranges
from robot import real
from trials import success

for field, (low, high) in ranges(1).items():
    print(f"{field:8s} drawn from {low:.2f} to {high:.2f}")
for name, width in (("sim only", 0), ("randomised", 1)):
    rows = []
    for seed in range(5):
        policy = sac.trained(ranges(width) if width else {}, seed=seed)
        rows.append((success(policy, pair.sim()), success(policy, real())))
    sim, rob = zip(*rows, strict=True)
    print(f"{name:10s} sim " + " ".join(f"{s:4.0%}" for s in sim)
          + "   robot " + " ".join(f"{r:4.0%}" for r in rob))
