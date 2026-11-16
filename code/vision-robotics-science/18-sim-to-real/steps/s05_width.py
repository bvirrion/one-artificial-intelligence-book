"""The width of the ranges: half of s04's, which does not reach the robot's damping or
friction, and two and a half times s04's, which reaches rods no motor of 2 N m can swing
up; three training seeds of each."""
import pair
import sac
from randomise import ranges
from robot import real
from trials import success

for width in (0.5, 2.5):
    viscous, coulomb = ranges(width)["viscous"][1], ranges(width)["coulomb"][1]
    rows = [(success(p, pair.sim()), success(p, real()))
            for p in (sac.trained(ranges(width), seed=seed) for seed in range(3))]
    sim, rob = zip(*rows, strict=True)
    print(f"width {width}: damping up to {viscous:.2f}, friction up to {coulomb:.2f}")
    sims, robs = (" ".join(f"{x:4.0%}" for x in xs) for xs in (sim, rob))
    print(f"   sim {sims}   robot {robs}")
