"""The gap by factor: the sim-trained policy on 'sim' with one of the robot's parameters at a
time, then with all of them. We may change one at a time only because the robot is a
simulator too."""
import pair
import sac
from robot import real
from trials import success

policy = sac.trained({})
for field, value in real()._asdict().items():
    params = pair.sim()._replace(**{field: value})
    before = getattr(pair.sim(), field)
    print(f"{field:8s} {before:4.2f} -> {value:4.2f}: {success(policy, params):4.0%}")
print(f"all five at once:      {success(policy, real()):4.0%}")
