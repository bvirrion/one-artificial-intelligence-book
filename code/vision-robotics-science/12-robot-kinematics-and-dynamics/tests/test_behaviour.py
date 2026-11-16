"""The chapter's methods against known answers, on lab/arm.py: the closed-form inverse, the
determinant law, damped least squares' bound, the null-space projector, the transform chain,
the singularity speed law and the static torque limit."""
import numpy as np
from lab.arm import PlanarArm

ARM = PlanarArm(lengths=(1.0, 0.8))


def elbow_up(x, y, arm=ARM):
    l1, l2 = arm.lengths
    q2 = -np.arccos((x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2))
    return np.array([np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2)), q2])


def test_closed_form_inverse_round_trips():
    rng = np.random.default_rng(0)
    for _ in range(200):
        r, a = rng.uniform(0.25, 1.75), rng.uniform(-np.pi, np.pi)
        point = r * np.array([np.cos(a), np.sin(a)])
        assert np.allclose(ARM.fk(elbow_up(*point)), point, atol=1e-12)


def test_determinant_law():
    rng = np.random.default_rng(1)
    for q in rng.uniform(-np.pi, np.pi, (100, 2)):
        assert abs(np.linalg.det(ARM.jacobian(q)) - 0.8 * np.sin(q[1])) < 1e-12


def test_damped_least_squares_bounds_joint_speeds():
    v = np.array([0.5, 0.0])
    for lam in (0.01, 0.05, 0.2):
        for q2 in (1e-6, 1e-3, 0.1):
            J = ARM.jacobian([0.0, q2])
            qd = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(2), v)
            assert np.linalg.norm(qd) <= np.linalg.norm(v) / (2 * lam) + 1e-9


def test_null_space_moves_no_hand():
    arm = PlanarArm(lengths=(0.7, 0.5, 0.3), masses=(1, 1, 1))
    rng = np.random.default_rng(2)
    for q in rng.uniform(-np.pi, np.pi, (50, 3)):
        J = arm.jacobian(q)
        N = np.eye(3) - np.linalg.pinv(J) @ J
        assert np.abs(J @ N @ rng.normal(size=3)).max() < 1e-12


def test_transform_chain_matches_fk():
    def chain(q, lengths):
        T = np.eye(3)
        for t, length in zip(q, lengths, strict=True):
            c, s = np.cos(t), np.sin(t)
            T = T @ np.array([[c, -s, length * c], [s, c, length * s], [0, 0, 1]])
        return T[:2, 2]
    q = np.array([0.4, -1.1, 0.7])
    arm = PlanarArm(lengths=(0.7, 0.5, 0.3), masses=(1, 1, 1))
    assert np.allclose(chain(q, arm.lengths), arm.fk(q), atol=1e-14)


def test_singularity_speed_law():
    v, y = np.array([0.5, 0.0]), 0.4
    edge = np.sqrt(1.8**2 - y * y)
    products = []
    for d in (1e-2, 1e-3, 1e-4):
        qd = np.linalg.solve(ARM.jacobian(elbow_up(edge - d, y)), v)
        products.append(np.degrees(np.linalg.norm(qd)) * np.sqrt(d))
    constant = np.degrees(0.5 * np.sqrt(1.8**2 + 0.8**2) * np.sqrt(edge) / (1.8 * np.sqrt(1.6)))
    assert abs(products[-1] - constant) < 0.02 and abs(products[0] - constant) < 0.3


def test_static_torque_limit():
    arm = PlanarArm(torque_limit=12.0)
    level = arm.gravity_torque([0.0, 0.0])[0]
    a = np.arccos(12 / level)
    assert abs(arm.gravity_torque([a, 0.0])[0] - 12) < 1e-9
    assert np.allclose(arm.accel([a, 0.0], [0, 0], arm.gravity_torque([a, 0.0])), 0, atol=1e-9)
    assert (arm.accel([0.0, 0.0], [0, 0], arm.gravity_torque([0.0, 0.0])) < 0).any()
