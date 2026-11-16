"""The chapter's machinery without a trained policy: the pendulum's equilibrium, the torque's
delay and the joint's friction, identification on a simulator whose parameters we set, the
randomisation ranges around the robot, and the pictures' styles."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import identify  # noqa: E402
import pictures  # noqa: E402
from pair import Params, Pendulums, run  # noqa: E402
from randomise import ranges  # noqa: E402
from robot import real  # noqa: E402


def at(params, angle, speed):
    env = Pendulums(params, [0])
    env.state[:] = [[angle, speed]]
    return env


def test_the_upright_rod_at_rest_stays_upright():
    env = at(Params(), 0.0, 0.0)
    for _ in range(20):
        env.step([0.0])
    assert np.allclose(env.state, 0.0) and env.upright().all()


def test_a_delay_of_two_substeps_takes_two_fifths_of_the_first_decision():
    plain, late = at(Params(), np.pi, 0.0), at(Params(delay=0.02), np.pi, 0.0)
    plain.step([2.0])
    late.step([2.0])
    assert plain.state[0, 1] == pytest.approx(3 * 2 * 0.05, rel=2e-2)
    assert late.state[0, 1] == pytest.approx(3 * 2 * 0.03, rel=2e-2)


def test_friction_holds_a_rod_that_gravity_barely_pulls():
    stuck, free = at(Params(coulomb=0.2), 0.01, 0.0), at(Params(), 0.01, 0.0)
    stuck.step([0.0])
    free.step([0.0])
    assert stuck.state[0, 1] == 0.0 and free.state[0, 1] > 0.0


def test_damping_slows_a_rod_at_the_bottom():
    env = at(Params(viscous=0.3), np.pi, 4.0)
    env.step([0.0])
    assert 3.0 < abs(env.state[0, 1]) < 4.0


def test_identification_with_the_lag_recovers_a_simulator_we_set():
    truth = Params(mass=1.3, viscous=0.1, coulomb=0.1, delay=0.02)
    found, _, r2 = identify.fit(*identify.record(truth), lag=True)
    assert r2 > 0.99
    for got, want in zip(found[:4], truth[:4], strict=True):
        assert abs(got - want) < 0.25 * want + 0.002


def test_the_ranges_of_width_one_cover_the_robot_and_width_zero_is_the_simulator():
    for field, value in real()._asdict().items():
        low, high = ranges(1)[field]
        assert low <= value <= high
        assert ranges(0)[field] == (getattr(Params(), field),) * 2


def test_a_policy_of_no_torque_never_balances_from_the_bottom():
    assert run(lambda obs: np.zeros(len(obs)), Params(), [5]) == 0.0


def test_the_styles_differ_and_the_pictures_repeat():
    sim, block = pictures.pictures(4, 0, "sim")
    again, _ = pictures.pictures(4, 0, "sim")
    real_style, same = pictures.pictures(4, 0, "real")
    assert sim.shape == (4, 3, 64, 64) and sim.dtype == np.uint8
    assert np.array_equal(sim, again) and np.array_equal(block, same)
    assert np.abs(sim.astype(int) - real_style).mean() > 30
