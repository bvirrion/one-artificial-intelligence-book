"""The chapter's tools against known answers: the QP's prediction against simulation, the
unconstrained QP against LQR, the soft penalty's gradient, iLQR's descent, the collocation
defects of a true trajectory, and the terminal constraint's recursive feasibility."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cartqp import U_MAX, WALL, A, B, Q, R, prediction, qp, solve  # noqa: E402
from ilqrkit import ilqr  # noqa: E402
from pendopt import DT, LIMIT, derivatives, rollout, wrap  # noqa: E402

P = solve_discrete_are(A, B, Q, R)


def test_prediction_matches_simulation():
    rng = np.random.default_rng(0)
    x0, u = rng.normal(size=2), rng.uniform(-2, 2, 7)
    S, T = prediction(7)
    x, states = x0.copy(), []
    for f in u:
        x = A @ x + B[:, 0] * f
        states.append(x)
    assert np.allclose(S @ x0 + T @ u, np.concatenate(states))


def test_unconstrained_qp_gives_the_lqr_gain():
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    for H in (1, 3, 12):
        G, F, _, _ = qp(H, P)
        gain = np.linalg.solve(G, F.T)[0]
        assert np.allclose(gain, K[0], atol=1e-10)


def test_mpc_respects_the_wall_and_the_motor():
    x = np.array([0.0, -1.8])
    for _ in range(30):
        out = solve(x, 20, P)
        assert out.success and abs(out.x[0]) <= U_MAX + 1e-9
        x = A @ x + B[:, 0] * out.x[0]
        assert x[0] >= WALL - 1e-6


def test_soft_penalty_gradient_is_exact():
    x0 = np.array([-0.85, -1.0])
    out = solve(x0, 3, P, soft=1e4)
    assert out.success
    G, F, S, T = qp(3, P)
    free = S @ x0

    def value(u):
        past = np.maximum(0.0, WALL - free[0::2] - T[0::2] @ u)
        return u @ G @ u + 2 * x0 @ F @ u + 1e4 * past @ past

    u = np.array([0.3, -0.2, 1.1])
    numeric = [(value(u + e) - value(u - e)) / 2e-6 for e in np.eye(3) * 1e-6]
    past = np.maximum(0.0, WALL - free[0::2] - T[0::2] @ u)
    grad = 2 * G @ u + 2 * x0 @ F - 2e4 * T[0::2].T @ past
    assert np.allclose(grad, numeric, rtol=1e-5, atol=1e-4)


def test_terminal_constraint_is_recursively_feasible():
    starts = np.random.default_rng(3).uniform([-0.6, -2.0], [0.6, 0.0], (20, 2))
    for start in starts:
        x = start.copy()
        out = solve(x, 4, P, terminal=True)
        if not out.success:
            continue
        for _ in range(25):
            out = solve(x, 4, P, terminal=True)
            assert out.success
            x = A @ x + B[:, 0] * out.x[0]


def test_pendulum_derivatives_match_finite_differences():
    from lab.rl_control import swing
    x, u = np.array([0.7, -1.3]), 0.4
    fx, fu, _, _ = derivatives(x)
    step = lambda s, a: np.asarray(swing(s, a)[0])  # noqa: E731
    num_x = np.column_stack([(step(x + e, u) - step(x - e, u)) / 2e-6 for e in np.eye(2) * 1e-6])
    num_u = (step(x, u + 1e-6) - step(x, u - 1e-6)) / 2e-6
    assert np.allclose(fx, num_x, atol=1e-5) and np.allclose(np.ravel(fu), num_u, atol=1e-5)
    assert DT == 0.05 and LIMIT == 2.0 and abs(wrap(3 * np.pi) + np.pi) < 1e-12


def test_ilqr_never_increases_the_cost_and_respects_the_limit():
    u, history, _ = ilqr(np.array([np.pi, 0.0]), np.zeros(30), iterations=15)
    assert all(b <= a + 1e-9 for a, b in zip(history, history[1:], strict=False))
    assert np.abs(u).max() <= LIMIT + 1e-12
    _, cost = rollout(np.array([np.pi, 0.0]), u)
    assert np.isclose(cost, history[-1])
