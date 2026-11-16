"""The pendulum of lab/rl_control.py for trajectory optimisation: the step, Book 4's cost
and their derivatives. Torques are clipped to the motor's 2 N m by the step itself."""
import numpy as np
from lab.rl_control import MAX_TORQUE, swing
from lab.rl_control import PEND_DT as DT


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rollout(x0, u):
    """The N + 1 states (N + 1, 2) from x0 under the N torques u, and the summed cost."""
    xs, total = [np.asarray(x0, float)], 0.0
    for uk in u:
        nxt, reward = swing(xs[-1], uk)
        xs.append(nxt)
        total -= float(reward)
    return np.array(xs), total


def derivatives(x):
    """f_x (2, 2), f_u (2,), l_x (2,), l_xx (2, 2) at one state; l_u = 0.002 u, l_uu = 0.002.
    The speed limit of 8 rad/s is ignored: the swing-up stays below it."""
    c = 15.0 * np.cos(x[0])
    fx = np.array([[1 + DT * DT * c, DT], [DT * c, 1.0]])
    fu = np.array([3 * DT * DT, 3 * DT])
    return fx, fu, np.array([2 * wrap(x[0]), 0.2 * x[1]]), np.diag([2.0, 0.2])


LIMIT = MAX_TORQUE
