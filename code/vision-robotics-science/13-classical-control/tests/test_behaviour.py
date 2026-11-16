"""The chapter's tools against known answers: linearisation against the pendulum's equations,
the Riccati iteration against SciPy, controllability's rank, the damping rule, the integral
term's zero steady-state error, the cart-pole's lost starts, and exact computed torque."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from controlkit import controllability, dlqr, linearise  # noqa: E402
from lab.rl_control import FORCE, advance, fallen, swing  # noqa: E402


def pendulum():
    return linearise(lambda x, u: swing(x, u[0])[0], [0.0, 0.0], [0.0])


def test_linearisation_matches_the_semi_implicit_step():
    A, B = pendulum()
    dt, a = 0.05, 1.5 * 10.0
    assert np.allclose(A, [[1 + dt * dt * a, dt], [dt * a, 1]], atol=1e-8)
    assert np.allclose(B.ravel(), [dt * dt * 3, dt * 3], atol=1e-8)


def test_riccati_iteration_matches_scipy_and_stabilises():
    A, B = pendulum()
    Q, R = np.diag([1.0, 0.1]), np.array([[0.001]])
    K, P, _ = dlqr(A, B, Q, R)
    assert np.allclose(P, solve_discrete_are(A, B, Q, R), rtol=1e-7)
    assert np.abs(np.linalg.eigvals(A - B @ K)).max() < 1


def test_controllability_rank():
    dt = 0.05
    A = np.kron(np.eye(2), [[1.0, dt], [0.0, 1.0]])
    assert np.linalg.matrix_rank(controllability(A, np.array([[0], [dt], [0], [dt]]))) == 2
    assert np.linalg.matrix_rank(controllability(A, np.array([[0, 0], [dt, 0], [0, 0], [0, dt]]))) == 4


def test_damping_rule_gives_a_double_pole():
    for kp, m in ((16.0, 1.0), (2.0, 0.02), (100.0, 1.0)):
        poles = np.roots([m, 2 * np.sqrt(kp * m), kp])
        assert np.allclose(poles, -np.sqrt(kp / m), atol=1e-6 * np.sqrt(kp / m))


def test_integral_term_removes_a_constant_disturbance():
    x, v, integral = 0.0, 0.0, 0.0
    for _ in range(30000):
        e = 1.0 - x
        integral += 1e-3 * e
        v += 1e-3 * (16 * e + 10 * integral - 8 * v - 0.855)
        x += 1e-3 * v
    assert abs(1 - x) < 1e-6 and abs(10 * integral - 0.855) < 1e-5


def test_lost_cartpole_starts_ask_for_more_than_the_motor():
    A, B = linearise(lambda x, u: advance(x, u[0]), np.zeros(4), [0.0])
    K = dlqr(A, B, np.diag([1.0, 0.1, 10.0, 0.1]), np.array([[0.01]]))[0]
    starts = np.random.default_rng(13).uniform(-1, 1, (100, 4)) * [1.0, 0.5, 0.15, 0.5]
    peaks, steps = [], []
    for start in starts:
        x, peak = start.copy(), 0.0
        for k in range(500):
            asked = float((-K @ x)[0])
            peak = max(peak, abs(asked))
            x = advance(x, float(np.clip(asked, -FORCE, FORCE)))
            if fallen(x):
                peaks.append(peak)
                steps.append(k + 1)
                break
    assert len(peaks) == 8 and min(peaks) > FORCE
    assert (round(min(peaks), 1), round(max(peaks), 1)) == (11.4, 21.6) and max(steps) * 0.02 < 0.5


def test_exact_computed_torque_tracks_a_joint_path():
    from lab.arm import PlanarArm
    arm, dt = PlanarArm(), 1e-3
    t = np.arange(0, 1.0, dt)
    plan = np.stack([0.3 + 0.5 * np.sin(2 * t), -0.8 + 0.4 * np.cos(3 * t)], 1)
    plan_d, q, qd, worst = np.gradient(plan, dt, axis=0), plan[0].copy(), np.zeros(2), 0.0
    plan_dd = np.gradient(plan_d, dt, axis=0)
    qd = plan_d[0].copy()
    for k in range(len(t) - 1):
        e, ed = plan[k] - q, plan_d[k] - qd
        tau = arm.mass_matrix(q) @ (plan_dd[k] + 20 * ed + 100 * e) + arm.bias(q, qd)
        q, qd = arm.step(q, qd, tau, dt)
        worst = max(worst, np.abs(plan[k + 1] - q).max())
    assert worst < 2e-3
