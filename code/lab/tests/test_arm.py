"""lab/arm.py against known answers: forward kinematics, the Jacobian by finite differences,
the two-link mass matrix in closed form, the static torque of the stretched arm, inverse
dynamics against Lagrange's equations, the integrators' energy, limits and the image."""
import numpy as np
import pytest
from lab.arm import PlanarArm


def test_forward_kinematics_and_reach():
    arm = PlanarArm()
    assert np.allclose(arm.fk([0, 0]), [1.8, 0])
    assert np.allclose(arm.fk([np.pi / 2, -np.pi / 2]), [0.8, 1.0])
    assert np.allclose(arm.joints([0, np.pi])[-1], [0.2, 0])


def test_jacobian_matches_finite_differences():
    arm = PlanarArm(lengths=(0.7, 0.5, 0.3), masses=(1, 1, 1))
    q, h = np.array([0.3, -0.8, 1.1]), 1e-6
    numeric = np.stack([(arm.fk(q + h * e) - arm.fk(q - h * e)) / (2 * h) for e in np.eye(3)], 1)
    assert np.abs(arm.jacobian(q) - numeric).max() < 1e-8


def test_two_link_mass_matrix_in_closed_form():
    arm = PlanarArm()
    (m1, m2), (l1, l2), (i1, i2) = arm.masses, arm.lengths, arm.inertia
    c2 = np.cos(0.7)
    m11 = i1 + i2 + m1 * (l1 / 2) ** 2 + m2 * (l1**2 + (l2 / 2) ** 2 + l1 * l2 * c2)
    m12 = i2 + m2 * ((l2 / 2) ** 2 + l1 * l2 / 2 * c2)
    m22 = i2 + m2 * (l2 / 2) ** 2
    assert np.allclose(arm.mass_matrix([0.3, 0.7]), [[m11, m12], [m12, m22]], atol=1e-12)


def test_static_torque_of_the_stretched_arm():
    arm = PlanarArm()
    g = arm.gravity
    assert np.allclose(arm.gravity_torque([0, 0]), [g * (1.0 * 0.5 + 0.8 * 1.4), g * 0.8 * 0.4])
    assert np.allclose(arm.gravity_torque([np.pi / 2, 0]), 0, atol=1e-12)


def test_inverse_dynamics_matches_lagrange():
    arm = PlanarArm()
    q, qd, qdd, h = np.array([0.3, 0.7]), np.array([0.5, -1.2]), np.array([0.2, -0.4]), 1e-6
    dm = [(arm.mass_matrix(q + h * e) - arm.mass_matrix(q - h * e)) / (2 * h) for e in np.eye(2)]
    lagrange = (arm.mass_matrix(q) @ qdd + sum(d * v for d, v in zip(dm, qd, strict=True)) @ qd
                - np.array([0.5 * qd @ d @ qd for d in dm]) + arm.gravity_torque(q))
    assert np.abs(lagrange - arm.inverse_dynamics(q, qd, qdd)).max() < 1e-8


def test_explicit_euler_gains_energy_and_semi_implicit_stays_close():
    arm = PlanarArm()
    drift = {}
    for name in ("explicit", "semi-implicit"):
        q, qd = np.array([-1.2, 0.2]), np.zeros(2)
        e0 = arm.energy(q, qd)
        for _ in range(5000):
            q, qd = arm.step(q, qd, np.zeros(2), 0.001, name)
        drift[name] = arm.energy(q, qd) - e0
    assert drift["explicit"] > 0.04 and abs(drift["semi-implicit"]) < 0.005


def test_torque_limit_and_damping():
    arm = PlanarArm(torque_limit=1.0, damping=0.5)
    q, qd = np.zeros(2), np.array([1.0, 0.0])
    limited = arm.accel(q, qd, [100.0, 0.0])
    assert np.allclose(limited, arm.accel(q, qd, [1.0, 0.0]))
    with pytest.raises(ValueError):
        arm.step(q, qd, [0, 0], 0.01, "rk4")


def test_render_shape_and_marks():
    image = PlanarArm().render([0.0, 0.0], size=64)
    assert image.shape == (3, 64, 64) and image.dtype == np.float32
    assert (image[0] > 0.8).any() and (image[2] > 0.7).any()
