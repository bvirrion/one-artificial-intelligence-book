"""Online adaptation: the randomised policy given its last 2 or 8 observations and torques,
so that it can infer the rod and joint it is on; tested on the robot and on a second robot
whose rod, friction and delay lie outside the training ranges."""
import sac
from pair import Params
from randomise import ranges
from robot import real
from trials import success

other = Params(mass=1.6, viscous=0.2, coulomb=0.4, delay=0.06, noise=0.1)  # outside
for memory in (0, 2, 8):
    rows = []
    for seed in range(3):
        policy = sac.trained(ranges(1), seed=seed, memory=memory)
        rows.append((success(policy, real()), success(policy, other)))
    rob, out = zip(*rows, strict=True)
    print(f"memory {memory}: robot " + " ".join(f"{r:4.0%}" for r in rob)
          + "   outside the ranges " + " ".join(f"{o:4.0%}" for o in out))
