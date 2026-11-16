"""Exercise 4: the sim-trained policy (seed 0) on 'sim' with each pair of the robot's
parameters changed, against each one alone."""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import pair  # noqa: E402
import sac  # noqa: E402
from robot import real  # noqa: E402
from trials import success  # noqa: E402

policy, robot = sac.trained({}), real()._asdict()
for a, b in itertools.combinations(robot, 2):
    params = pair.sim()._replace(**{a: robot[a], b: robot[b]})
    print(f"{a} and {b}: {success(policy, params):.0%}")
