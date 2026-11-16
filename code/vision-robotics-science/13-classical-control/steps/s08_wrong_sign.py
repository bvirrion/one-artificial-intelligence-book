"""The same design from a model with one sign wrong: the gravity term of A, A[1, 0], as if
the pendulum hung down; or the sign of B, as if the motor were wired the other way round.
Each gain is computed without complaint, then run on the real pendulum from 5 degrees."""
import numpy as np
from controlkit import dlqr, linearise
from lab.rl_control import PEND_DT, swing


def step(x, u):
    return swing(x, u[0])[0]


A, B = linearise(step, [0.0, 0.0], [0.0])
hanging = A.copy()
hanging[1, 0] = -hanging[1, 0]
Q, R = np.diag([1.0, 0.1]), np.array([[0.001]])
for name, model, b in (("right model", A, B), ("gravity flipped", hanging, B),
                       ("motor flipped", A, -B)):
    K = dlqr(model, b, Q, R)[0]
    on_model = np.abs(np.linalg.eigvals(model - b @ K)).max()
    on_truth = np.abs(np.linalg.eigvals(A - B @ K)).max()
    x, fell = np.array([np.radians(5.0), 0.0]), None
    for k in range(1, 101):
        x = step(x, -K @ x)
        if fell is None and abs(x[0]) > np.pi / 2:
            fell = k * PEND_DT
    print(f"{name}: K = {K.round(2).ravel().tolist()}")
    print(f"  largest |eigenvalue| {on_model:.4f} on its model, "
          f"{on_truth:.4f} on the pendulum")
    print(f"  from 5 deg: {f'past horizontal after {fell:.2f} s' if fell else 'held'}")
