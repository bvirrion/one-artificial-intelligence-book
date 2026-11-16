"""Exercise 3: Newton's method for the hand at (0.9, 0.9) from 400 random starting
configurations. Which of the two solutions (elbow up, q2 < 0; elbow down, q2 > 0) each
start reaches, how many fail to converge in 20 steps, and the two solutions themselves."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8))
target, rng = np.array([0.9, 0.9]), np.random.default_rng(3)
found, failed = {}, 0
for q in rng.uniform(-np.pi, np.pi, (400, 2)):
    for _ in range(20):
        try:
            q = q + np.linalg.solve(arm.jacobian(q), target - arm.fk(q))
        except np.linalg.LinAlgError:
            break
    if np.linalg.norm(target - arm.fk(q)) > 1e-9:
        failed += 1
        continue
    q = (q + np.pi) % (2 * np.pi) - np.pi
    key = "elbow down" if q[1] > 0 else "elbow up"
    found.setdefault(key, []).append(q)
for key, qs in sorted(found.items()):
    q = np.degrees(np.mean(qs, 0))
    print(f"{key}: {len(qs)} starts, q = ({q[0]:.1f}, {q[1]:.1f}) deg")
print(f"not converged in 20 steps: {failed}")
