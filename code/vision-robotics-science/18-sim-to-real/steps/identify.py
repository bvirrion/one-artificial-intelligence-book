"""System identification for the pendulums of pair.py: log a robot under random torques, then
fit the simulator's own equation of motion to the log by least squares,

    accel = g sin(angle) + (3 / mass) (torque - viscous speed - coulomb sign(speed)),

optionally with the torque of the decision before as one more regressor, for a delay.

    record(params, seed=7) -> states (201, 2), torques (200,)
    fit(states, torques, lag) -> Params, coefficients, R^2 of the fit
"""
import numpy as np
from lab.rl_control import PEND_DT
from pair import Params, Pendulums


def record(params, seed=7, n=200):
    rng = np.random.default_rng(seed)
    robot = Pendulums(params, [seed])        # we run the robot; we never read its fields
    torques = rng.uniform(-1.4, 1.4, n)      # n decisions of 50 ms, below the speed limit
    states = [robot.state[0].copy()]
    for torque in torques:
        robot.step([torque])
        states.append(robot.state[0].copy())
    return np.array(states), torques


def fit(states, torques, lag):
    angle = (states[:-1, 0] + states[1:, 0]) / 2       # each decision's midpoint
    speed = (states[:-1, 1] + states[1:, 1]) / 2
    accel = (states[1:, 1] - states[:-1, 1]) / PEND_DT
    columns = [np.sin(angle), torques, -speed, -np.sign(speed)]
    if lag:
        columns.insert(2, np.r_[0.0, torques[:-1]])   # the torque of the decision before
    X = np.stack(columns, 1)
    coef, *_ = np.linalg.lstsq(X, accel, rcond=None)
    b0, c, d = coef[1], coef[-2], coef[-1]
    late = coef[2] if lag else 0.0
    b = b0 + late                                     # the torque's whole effect
    r2 = 1 - np.mean((X @ coef - accel) ** 2) / accel.var()
    found = Params(*(float(x) for x in (3 / b, c / b, d / b, PEND_DT * late / b)))
    return found, coef, r2
