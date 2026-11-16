"""A planar arm of revolute joints: Book 14, chapter 12, used in chapters 13 to 21.

The arm moves in a vertical plane: x to the right, y up, gravity along -y, metres, kilograms,
seconds. Joint angles are relative: q[0] turns the first link from the +x axis, q[i] turns
link i from the direction of link i - 1, so q = 0 stretches the arm along +x. Each link is a
uniform rod of mass m and length l (moment of inertia m l^2 / 12 about its centre). Torques
are in newton-metres, positive anticlockwise.
"""
import numpy as np


def _perp(v):
    """v turned by +90 degrees: (x, y) -> (-y, x), over the last axis."""
    return np.stack([-v[..., 1], v[..., 0]], -1)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class PlanarArm:
    def __init__(self, lengths=(1.0, 0.8), masses=(1.0, 0.8), damping=0.0, torque_limit=None, gravity=9.81):
        self.lengths = np.asarray(lengths, float)
        self.masses = np.asarray(masses, float)
        self.n = len(self.lengths)
        self.damping, self.torque_limit, self.gravity = damping, torque_limit, gravity
        self.inertia = self.masses * self.lengths**2 / 12

    def angles(self, q):
        """Absolute angle of each link from +x."""
        return np.cumsum(np.asarray(q, float))

    def joints(self, q):
        """Positions (n + 1, 2) of the base, every joint and the hand."""
        th = self.angles(q)
        steps = self.lengths[:, None] * np.stack([np.cos(th), np.sin(th)], -1)
        return np.vstack([np.zeros(2), np.cumsum(steps, 0)])

    def fk(self, q):
        """Forward kinematics: the hand's position (2,)."""
        return self.joints(q)[-1]

    def jacobian(self, q):
        """The manipulator Jacobian (2, n): column j is d(hand)/d(q_j), the hand's offset from
        joint j turned by 90 degrees."""
        p = self.joints(q)
        return _perp(p[-1] - p[:-1]).T

    def centres(self, q):
        p = self.joints(q)
        return (p[:-1] + p[1:]) / 2

    def inverse_dynamics(self, q, qd, qdd, gravity=True):
        """Torques (n,) that give accelerations qdd at (q, qd), by the recursive Newton-Euler
        method: velocities and accelerations out along the chain, forces back in. Gravity
        enters as an upward acceleration of the base."""
        th, w, a = self.angles(q), np.cumsum(qd), np.cumsum(qdd)
        u = np.stack([np.cos(th), np.sin(th)], -1)
        acc = np.array([0.0, self.gravity if gravity else 0.0])
        ac, r_half = [], self.lengths[:, None] / 2 * u
        for i in range(self.n):
            ac.append(acc + a[i] * _perp(r_half[i]) - w[i] ** 2 * r_half[i])
            acc = acc + a[i] * _perp(2 * r_half[i]) - w[i] ** 2 * 2 * r_half[i]
        tau, f_next, t_next = np.zeros(self.n), np.zeros(2), 0.0
        for i in reversed(range(self.n)):
            f = self.masses[i] * ac[i] + f_next
            t = (self.inertia[i] * a[i] + t_next + _cross(r_half[i], self.masses[i] * ac[i])
                 + _cross(2 * r_half[i], f_next))
            tau[i], f_next, t_next = t, f, t
        return tau

    def mass_matrix(self, q):
        """M(q) (n, n): column j is the torque that gives a unit acceleration of joint j alone,
        with no velocity and no gravity."""
        zero = np.zeros(self.n)
        return np.stack([self.inverse_dynamics(q, zero, e, gravity=False) for e in np.eye(self.n)], 1)

    def bias(self, q, qd):
        """Coriolis, centrifugal and gravity torques (n,): M(q) qdd + bias(q, qd) = tau."""
        return self.inverse_dynamics(q, qd, np.zeros(self.n))

    def gravity_torque(self, q):
        """The torque g(q) that holds the arm still at q."""
        return self.bias(q, np.zeros(self.n))

    def accel(self, q, qd, tau):
        """Joint accelerations under torques tau, after the torque limit and joint damping."""
        tau = np.asarray(tau, float)
        if self.torque_limit is not None:
            tau = np.clip(tau, -self.torque_limit, self.torque_limit)
        tau = tau - self.damping * np.asarray(qd, float)
        return np.linalg.solve(self.mass_matrix(q), tau - self.bias(q, qd))

    def step(self, q, qd, tau, dt, integrator="semi-implicit"):
        """One step of length dt: 'explicit' Euler moves q with the old velocity; 'semi-implicit'
        (symplectic) Euler updates the velocity first and moves q with the new one."""
        q, qd = np.asarray(q, float), np.asarray(qd, float)
        qdd = self.accel(q, qd, tau)
        if integrator == "explicit":
            return q + dt * qd, qd + dt * qdd
        if integrator == "semi-implicit":
            qd = qd + dt * qdd
            return q + dt * qd, qd
        raise ValueError(f"unknown integrator {integrator!r}")

    def energy(self, q, qd):
        """Kinetic plus potential energy (J), the potential measured from the base's height."""
        qd = np.asarray(qd, float)
        kinetic = 0.5 * qd @ self.mass_matrix(q) @ qd
        return float(kinetic + self.gravity * self.masses @ self.centres(q)[:, 1])

    def render(self, q, size=64, extent=None):
        """An image (3, size, size) float32 of the arm: links in dark grey on a light background,
        joints and the hand marked; the base at the centre, `extent` metres from centre to edge
        (default: the arm's reach plus 10 %)."""
        extent = extent or 1.1 * self.lengths.sum()
        p = self.joints(q)
        c = (np.arange(size) + 0.5) / size * 2 * extent - extent
        x, y = np.meshgrid(c, -c)
        pix = np.stack([x, y], -1)
        image = np.ones((size, size, 3)) * [0.93, 0.93, 0.9]
        width = 0.035 * extent
        for a, b in zip(p[:-1], p[1:], strict=True):
            t = np.clip(((pix - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
            near = np.linalg.norm(pix - (a + t[..., None] * (b - a)), axis=-1) < width
            image[near] = [0.25, 0.25, 0.3]
        for k, point in enumerate(p):
            colour = [0.85, 0.3, 0.2] if k == len(p) - 1 else [0.2, 0.45, 0.8]
            image[np.linalg.norm(pix - point, axis=-1) < 1.6 * width] = colour
        return image.transpose(2, 0, 1).astype(np.float32)
