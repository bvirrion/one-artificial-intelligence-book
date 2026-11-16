"""System identification with a delay: the torque of the decision before joins the fit; its
share of the torque's effect is the share of a decision by which the torque arrives late.
Then the identified simulator as a test bench: a policy trained near it, and the five
randomised policies of s04 scored on it and on the robot."""
import identify
import sac
from randomise import ranges
from robot import real
from trials import success

states, torques = identify.record(real())
found, coef, r2 = identify.fit(states, torques, lag=True)
print("fit: accel = {:.2f} sin(angle) + {:.3f} torque".format(*coef[:2])
      + f" + {coef[2]:.3f} torque before")
print("              - {:.3f} speed - {:.3f} sign(speed)".format(*coef[3:]))
print(f"the fit explains {r2:.1%} of the variance of the acceleration")
print("identified: " + ", ".join(f"{k} {v:.3f}" for k, v in found._asdict().items()))

near = {k: (0.8 * v, 1.2 * v) for k, v in found._asdict().items()}
near["noise"] = (0.0, 0.2)
policy = sac.trained(near)
print(f"trained near the identified simulator: {success(policy, found):.0%} on it")
policies = [sac.trained(ranges(1), seed=seed) for seed in range(5)]
print("randomised, on the identified simulator: "
      + " ".join(f"{success(p, found):4.0%}" for p in policies))
print("randomised, on the robot:                "
      + " ".join(f"{success(p, real()):4.0%}" for p in policies))
