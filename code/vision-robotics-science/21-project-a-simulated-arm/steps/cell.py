"""Ch. 21's task: the arm of lab/arm_contact.py pushes the block along the table to a green
mark, from any start, within 10 s. Every decision of 0.1 s commands the hand's velocity,
which a task-space PD loop with gravity compensation tracks.

    Start(seed) -> the block, the mark and the hand's start, drawn from one seed
    Cell(start, mass=1.0, mu=1.0, noise=0.0, shift=0.0, width=1.0, bias=0.0): the scene,
        perturbed; mass, mu and width multiply the nominal block's; noise is the spread (m)
        added to every position the controller reads, bias (m) an error added to the block's;
        shift (m) moves the camera right
    .observe() -> (picture (3, 64, 64) uint8, joints (4,)); .state() what a controller reads
    .act(v); .success(); .error() the block's distance from the mark
    STARTS: the 100 seeds of the acceptance test
"""
from dataclasses import dataclass

import numpy as np
from lab.arm_contact import PushScene, reach_torque

DECISION, STEPS, SPEED = 0.1, 100, 0.5              # s; decisions (10 s); m/s, the hand
WINDOW, SIZE = (0.3, 1.6, -0.7, 0.6), 64            # x0, x1, y0, y1 (m); pixels
TOL = 0.02                                          # m: success, the block this near the mark
STARTS = list(range(1000, 1100))


@dataclass
class Start:
    block: float
    mark: float
    hand: np.ndarray

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.block = rng.uniform(0.75, 1.25)
        while True:
            self.mark = rng.uniform(0.6, 1.4)
            if abs(self.mark - self.block) > 0.1:
                break
        self.hand = rng.uniform([0.5, -0.3], [1.4, -0.1])


def ik(arm, p):
    """The elbow-down configuration that puts the hand at p."""
    l1, l2 = arm.lengths
    c2 = (p[0] ** 2 + p[1] ** 2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    q2 = -np.arccos(np.clip(c2, -1, 1))
    q1 = np.arctan2(p[1], p[0]) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    return np.array([q1, q2])


class Cell:
    def __init__(self, start, mass=1.0, mu=1.0, noise=0.0, shift=0.0, width=1.0, bias=0.0,
                 seed=0):
        self.scene = PushScene(dt=0.02, substeps=5)
        s = self.scene
        s.block_mass, s.mu, s.size = s.block_mass * mass, s.mu * mu, s.size * width
        s.reset(q=ik(s.arm, start.hand), block_x=start.block)
        self.mark, self.noise, self.shift, self.bias = start.mark, noise, shift, bias
        self.rng = np.random.default_rng(seed)

    def act(self, v):
        """Track the hand velocity v (clipped to SPEED) for one decision."""
        s, v = self.scene, np.clip(np.asarray(v, float), -SPEED, SPEED)
        for _ in range(int(round(DECISION / s.dt))):
            s.step(reach_torque(s.arm, s.q, s.qd, s.hand() + v * 15.0 / 80.0))

    def error(self):
        return abs(self.scene.block_x - self.mark)

    def success(self):
        return bool(self.error() < TOL)

    def state(self):
        """What the controller reads: hand (x, y), hand velocity, block x and velocity, the
        mark; positions with the sensor noise added."""
        s = self.scene
        hand_v = s.arm.jacobian(s.q) @ s.qd
        hand = s.hand() + self.rng.normal(0, self.noise, 2) if self.noise else s.hand()
        block = s.block_x + self.rng.normal(0, self.noise) if self.noise else s.block_x
        return np.r_[hand, hand_v, block + self.bias, s.block_v, self.mark]

    def observe(self):
        """What the policy reads: the picture and the joints' angles and speeds."""
        s = self.scene
        return render(self), np.r_[s.q, s.qd].astype(np.float32)


def render(cell, size=SIZE):
    """The window around the work, seen by a camera moved `shift` m to the right: the arm,
    the block (orange) and the mark (green) on the table."""
    s, (x0, x1, y0, y1) = cell.scene, WINDOW
    xs = x0 + cell.shift + (np.arange(size) + 0.5) / size * (x1 - x0)
    ys = y1 - (np.arange(size) + 0.5) / size * (y1 - y0)
    pix = np.stack(np.meshgrid(xs, ys), -1)
    image = np.ones((size, size, 3)) * [0.93, 0.93, 0.9]
    image[pix[..., 1] < s.table_y] = [0.55, 0.4, 0.25]
    mark = (np.abs(pix[..., 0] - cell.mark) < 0.02) & (pix[..., 1] < s.table_y)
    image[mark] = [0.2, 0.7, 0.3]
    box = (np.abs(pix[..., 0] - s.block_x) <= s.size / 2) & (pix[..., 1] >= s.table_y)
    image[box & (pix[..., 1] <= s.table_y + s.size)] = [0.95, 0.6, 0.15]
    p = s.arm.joints(s.q)
    for a, b in zip(p[:-1], p[1:], strict=True):
        t = np.clip(((pix - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        near = pix - (a + t[..., None] * (b - a))
        image[np.linalg.norm(near, axis=-1) < 0.025] = [0.25, 0.25, 0.3]
    image[np.linalg.norm(pix - p[1], axis=-1) < 0.035] = [0.2, 0.45, 0.8]
    image[np.linalg.norm(pix - p[-1], axis=-1) < s.hand_radius] = [0.85, 0.3, 0.2]
    return (image.transpose(2, 0, 1) * 255).round().astype(np.uint8)
