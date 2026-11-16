"""Contact for the planar arm of lab/arm.py: a block that slides on a table, pushed by the
hand. Book 14's chapter 16 writes it; its chapters 17 to 21 use it.

The arm's base is at the origin of a vertical plane (x right, y up). The table's top is the
line y = table_y; the block is a box of width and height `size` resting on it, free to slide
along x only. The hand is a disc of radius `hand_radius`. The hand touches the block and the
table through penalty springs (stiffness k, damping c); the table holds the block up and
resists its sliding with Coulomb friction, either smoothed (contact="penalty":
-mu N tanh(v / eps)) or exact (contact="impulse": a velocity-level friction impulse clipped
to the cone, |lambda| <= mu N dt, which can stick).

    scene = PushScene(); scene.reset(); scene.step(tau)   # one control period of `dt` seconds
    scene.q, scene.qd, scene.block_x, scene.block_v, scene.hand(), scene.time
    scene.observe() -> (q, qd, hand, block x, block v) as one vector
    scene.render(size=64, target=None, extent=None) -> (3, size, size) float32
    One block per scene; a chapter that needs several composes scenes or subclasses this.
    reach_torque(arm, q, qd, target, kp=80.0, kd=15.0) -> joint torques that pull the hand
        to a target point, with gravity compensated
"""
import numpy as np

from lab.arm import PlanarArm

DEFAULT_Q = (0.44, -2.27)                   # the hand at about (0.7, -0.35), above the table


def reach_torque(arm, q, qd, target, kp=80.0, kd=15.0):
    """Task-space PD on the hand plus gravity compensation: J^T (kp e - kd J qd) + g(q)."""
    J = arm.jacobian(q)
    force = kp * (np.asarray(target, float) - arm.fk(q)) - kd * (J @ np.asarray(qd, float))
    return J.T @ force + arm.gravity_torque(q)


class PushScene:
    def __init__(self, arm=None, table_y=-0.5, size=0.1, block_mass=0.5, mu=0.3,
                 contact="impulse", k=2000.0, c=20.0, hand_radius=0.04, dt=0.01,
                 substeps=10, eps=0.01, gravity=9.81, colour=(0.95, 0.6, 0.15)):
        if contact not in ("impulse", "penalty"):
            raise ValueError(f"unknown contact model {contact!r}")
        self.arm = arm or PlanarArm(damping=0.5)
        self.table_y, self.size, self.block_mass, self.mu = table_y, size, block_mass, mu
        self.contact, self.k, self.c, self.hand_radius = contact, k, c, hand_radius
        self.dt, self.substeps, self.eps, self.gravity = dt, substeps, eps, gravity
        self.colour = tuple(colour)
        self.reset()

    @property
    def physics_dt(self):
        return self.dt / self.substeps

    def reset(self, q=DEFAULT_Q, block_x=1.0):
        self.q, self.qd = np.array(q, float), np.zeros(self.arm.n)
        self.block_x, self.block_v, self.time = float(block_x), 0.0, 0.0
        return self.observe()

    def hand(self):
        return self.arm.fk(self.q)

    def observe(self):
        return np.r_[self.q, self.qd, self.hand(), self.block_x, self.block_v]

    def _hand_forces(self, hand, hand_v):
        """Penalty forces on the hand from the block and from the table; the block's share."""
        half, r = self.size / 2, self.hand_radius
        lo = np.array([self.block_x - half, self.table_y])
        hi = np.array([self.block_x + half, self.table_y + self.size])
        nearest = np.clip(hand, lo, hi)
        gap = hand - nearest
        dist = np.linalg.norm(gap)
        on_hand, on_block = np.zeros(2), np.zeros(2)
        if dist < r and dist > 1e-12:
            n = gap / dist
            rel = (hand_v - np.array([self.block_v, 0.0])) @ n
            push = max(0.0, self.k * (r - dist) - self.c * rel)
            on_hand, on_block = push * n, -push * n
        depth = self.table_y + r - hand[1]
        if depth > 0 and not lo[0] - r < hand[0] < hi[0] + r:
            on_hand = on_hand + np.array([0.0, max(0.0, self.k * depth - self.c * hand_v[1])])
        return on_hand, on_block

    def step(self, tau):
        """Advance one control period with joint torques tau held, in `substeps` steps."""
        h = self.physics_dt
        for _ in range(self.substeps):
            hand, hand_v = self.hand(), self.arm.jacobian(self.q) @ self.qd
            on_hand, on_block = self._hand_forces(hand, hand_v)
            total = np.asarray(tau, float) + self.arm.jacobian(self.q).T @ on_hand
            self.q, self.qd = self.arm.step(self.q, self.qd, total, h)
            normal = max(0.0, self.block_mass * self.gravity - on_block[1])
            if self.contact == "penalty":
                force = on_block[0] - self.mu * normal * np.tanh(self.block_v / self.eps)
                self.block_v += h * force / self.block_mass
            else:
                free = self.block_v + h * on_block[0] / self.block_mass
                limit = self.mu * normal * h
                stop = np.clip(-self.block_mass * free, -limit, limit)   # inside the cone
                self.block_v = free + stop / self.block_mass
            self.block_x += h * self.block_v
            self.time += h
        return self.observe()

    def render(self, size=64, target=None, extent=None):
        """The arm's image from lab/arm.py with the table (brown line), the block (in
        `colour`, orange by default) and an optional target position on the table (green)."""
        extent = extent or 1.1 * self.arm.lengths.sum()
        image = self.arm.render(self.q, size=size, extent=extent).transpose(1, 2, 0).copy()
        c = (np.arange(size) + 0.5) / size * 2 * extent - extent
        x, y = np.meshgrid(c, -c)
        pixel = 2 * extent / size
        table = (np.abs(y - self.table_y + pixel / 2) < pixel) & (np.abs(x) < extent)
        image[table] = [0.55, 0.4, 0.25]
        block = (np.abs(x - self.block_x) <= self.size / 2) & (y >= self.table_y)
        image[block & (y <= self.table_y + self.size)] = self.colour
        if target is not None:
            below = np.abs(y - self.table_y + 2 * pixel) < pixel
            mark = (np.abs(x - target) < max(pixel, 0.02)) & below
            image[mark] = [0.2, 0.7, 0.3]
        return image.transpose(2, 0, 1).astype(np.float32)
