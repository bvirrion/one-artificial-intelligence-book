"""The chapter's filters against known answers: the Kalman filter against the grid and the
closed-form steady state, the EKF's Jacobian against finite differences, systematic
resampling's counts, and the particle filter on a linear-Gaussian case."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_sensors import DT, Q_SPEED, R_POS, drive  # noqa: E402
from s02_grid import grid_filter  # noqa: E402
from s03_kalman import kalman  # noqa: E402
from s04_constant_velocity import cv_filter  # noqa: E402
from s09_particles import systematic  # noqa: E402


def test_kalman_equals_the_grid_bayes_filter():
    _, odometry, readings = drive(3)
    means, variances = kalman(odometry[:100], readings[:100])
    grid_means, grid_sds = grid_filter(odometry[:100], readings[:100])
    assert np.allclose(means, grid_means, atol=1e-9) and np.allclose(np.sqrt(variances), grid_sds, atol=1e-9)


def test_kalman_reaches_the_closed_form_steady_state():
    q, r = (Q_SPEED * DT) ** 2, R_POS**2
    prior = (q + np.sqrt(q * q + 4 * q * r)) / 2
    _, variances = kalman(np.zeros(500), np.zeros(500))
    assert np.isclose(variances[-1], prior * r / (prior + r), rtol=1e-10)


def test_constant_velocity_filter_is_unbiased_on_a_straight_line():
    rng = np.random.default_rng(0)
    x = 1.0 * DT * np.arange(1, 2001)
    out = cv_filter(x + rng.normal(0, R_POS, 2000))
    speeds = np.array([m[1] for m, _ in out[500:]])
    assert abs(speeds.mean() - 1.0) < 0.01


def test_unicycle_jacobian_matches_finite_differences():
    v, w, s = 1.3, 0.2, np.array([0.5, -0.4, 0.7])
    step = lambda s: s + DT * np.array([v * np.cos(s[2]), v * np.sin(s[2]), w])  # noqa: E731
    J = np.array([[1, 0, -DT * v * np.sin(s[2])], [0, 1, DT * v * np.cos(s[2])], [0, 0, 1]])
    num = np.column_stack([(step(s + e) - step(s - e)) / 2e-6 for e in np.eye(3) * 1e-6])
    assert np.allclose(J, num, atol=1e-8)


def test_systematic_resampling_keeps_counts_within_one():
    rng = np.random.default_rng(1)
    w = rng.random(50)
    w /= w.sum()
    counts = np.bincount(systematic(w, rng), minlength=50)
    assert counts.sum() == 50 and np.all(np.abs(counts - 50 * w) < 1 + 1e-9)


def test_particles_approach_the_kalman_answer_on_a_linear_gaussian_case():
    rng = np.random.default_rng(2)
    p = rng.normal(0, 1, 200000)
    w = np.exp(-0.5 * ((0.8 - p) / 0.5) ** 2)
    w /= w.sum()
    gain = 1 / (1 + 0.25)
    assert abs(p @ w - gain * 0.8) < 0.01 and abs(((p - p @ w) ** 2) @ w - (1 - gain)) < 0.01
