"""System identification: 10 s of the robot under random torques, the simulator's equation
of motion fitted to it, and a policy trained on the identified simulator."""
import identify
import sac
from robot import real
from trials import success

states, torques = identify.record(real())
found, coef, r2 = identify.fit(states, torques, lag=False)
print("fit: accel = {:.2f} sin(angle) + {:.3f} torque".format(*coef[:2]))
print("              - {:.3f} speed - {:.3f} sign(speed)".format(*coef[2:]))
print(f"the fit explains {r2:.1%} of the variance of the acceleration")
print("identified: " + ", ".join(f"{k} {v:.2f}" for k, v in found._asdict().items()))

policy = sac.trained({k: (v, v) for k, v in found._asdict().items()})
print(f"trained on the identified simulator: {success(policy, found):.0%} on it, "
      f"{success(policy, real()):.0%} on the robot")
