"""The chapter's contact laws against known answers: the penalty floor's depth and bounce,
the stable step of semi-implicit Euler, Coulomb's slide distance in both friction models,
sticking and sliding on a slope with impulses, and the tunnelling fraction."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_drop import G, drop, first_bounce  # noqa: E402
from s04_friction import MU, slide  # noqa: E402
from s06_impulse import contact_step, slide_impulse  # noqa: E402
from s10_tunnel import WALL, fly, fly_swept  # noqa: E402


def test_undamped_floor_sinks_by_the_energy_balance_and_returns_the_ball():
    for k in (1e3, 1e4):
        heights = drop(k, dt=1e-4)
        depth = (G + np.sqrt(G * G + 2 * k * G)) / k
        assert abs(-heights.min() - depth) < 0.01 * depth
        assert abs(first_bounce(heights) - 1.0) < 0.005


def test_stable_step_is_two_root_m_over_k():
    k = 1e6
    limit = 2 * np.sqrt(1 / k)
    for factor, bounded in ((0.99, True), (1.01, False)):
        h, x, v = factor * limit, 1.0, 0.0
        for _ in range(2000):
            v -= h * k * x
            x += h * v
        assert (abs(x) < 20) == bounded


def test_both_friction_models_slide_coulombs_distance():
    expected = 1.0 / (2 * MU * G)
    assert abs(slide(1.0, dt=1e-4)[-1] - expected) < 0.001
    assert abs(slide_impulse(1.0, dt=1e-4)[-1] - expected) < 0.001


def test_impulses_stick_inside_the_cone_and_slide_outside():
    vn, vt = 0.0, 0.0
    for _ in range(1000):
        vn, vt = contact_step(vn, vt, 1e-3, np.radians(10))
    assert vt == 0.0 and vn == 0.0
    slope = np.radians(30)
    vn, vt = contact_step(0.0, 0.0, 1e-3, slope)
    assert np.isclose(vt, -1e-3 * G * (np.sin(slope) - MU * np.cos(slope)))


def test_tunnelling_fraction_is_one_minus_thickness_over_step():
    thickness = WALL[1] - WALL[0]
    for speed in (25, 50):
        starts = (np.arange(200) + 0.5) / 200 * speed * 1e-3
        through = np.mean([fly(s, speed) > WALL[1] for s in starts])
        assert abs(through - (1 - thickness / (speed * 1e-3))) < 0.01
        assert not any(fly_swept(s, speed) > WALL[1] for s in starts)
