"""Ch. 17's task: the arm of lab/arm_contact.py pushes the block to a green mark, past a
round obstacle that hangs in its way. A policy sees a 64 x 64 picture and the hand's
position and velocity, and commands the hand's velocity every 0.1 s.

    Task(seed)  .observe() -> (image (3, 64, 64), state (4,))  .act(v)  .success()
    demonstrate(seed, side) -> (task, images, states, actions), side +1 over, -1 under
"""
import numpy as np
from lab.arm_contact import PushScene, reach_torque

DECISION, STEPS, SPEED, HIT = 0.1, 50, 0.5, 0.10       # s; decisions; m/s; hand-obstacle
WINDOW, SIZE = (0.3, 1.6, -0.7, 0.6), 64            # x0, x1, y0, y1 (m); pixels
LOW, TARGET = -0.45, 1.25                               # pushing height (m); the mark (m)


def ik(arm, p):
    """The elbow-down configuration that puts the hand at p (the arm's two links)."""
    l1, l2 = arm.lengths
    c2 = (p[0] ** 2 + p[1] ** 2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    q2 = -np.arccos(np.clip(c2, -1, 1))
    q1 = np.arctan2(p[1], p[0]) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    return np.array([q1, q2])


class Task:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.scene = PushScene(dt=0.02, substeps=5)
        self.start = np.array([0.45, -0.28]) + rng.uniform(-0.03, 0.03, 2)
        self.obstacle = np.array([0.70, -0.28]) + rng.uniform(-0.02, 0.02, 2)
        block = rng.uniform(0.95, 1.10)
        self.target = TARGET
        self.scene.reset(q=ik(self.scene.arm, self.start), block_x=block)
        self.hit = False

    def act(self, v):
        """Track the hand velocity v (clipped to SPEED) for one decision of 0.1 s."""
        s, v = self.scene, np.clip(np.asarray(v, float), -SPEED, SPEED)
        for _ in range(int(round(DECISION / s.dt))):
            s.step(reach_torque(s.arm, s.q, s.qd, s.hand() + v * 15.0 / 80.0))
            self.hit |= bool(np.linalg.norm(s.hand() - self.obstacle) < HIT)

    def success(self, tol=0.03):
        return not self.hit and abs(self.scene.block_x - self.target) < tol

    def observe(self):
        s = self.scene
        hand_v = s.arm.jacobian(s.q) @ s.qd
        return render(self), np.r_[s.hand(), hand_v].astype(np.float32)


def render(task, size=SIZE):
    """The window around the work: arm, obstacle (grey), block (orange), mark (green)."""
    s, (x0, x1, y0, y1) = task.scene, WINDOW
    xs = x0 + (np.arange(size) + 0.5) / size * (x1 - x0)
    ys = y1 - (np.arange(size) + 0.5) / size * (y1 - y0)
    pix = np.stack(np.meshgrid(xs, ys), -1)
    image = np.ones((size, size, 3)) * [0.93, 0.93, 0.9]
    image[pix[..., 1] < s.table_y] = [0.55, 0.4, 0.25]
    mark = (np.abs(pix[..., 0] - task.target) < 0.02) & (pix[..., 1] < s.table_y)
    image[mark] = [0.2, 0.7, 0.3]
    ball = np.linalg.norm(pix - task.obstacle, axis=-1) < HIT - s.hand_radius
    image[ball] = [0.5, 0.5, 0.5]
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


def waypoints(task, side):
    """Over (+1): up, across above the obstacle, down behind it. Under (-1): down, across."""
    o, pre = task.obstacle, np.array([task.scene.block_x - 0.11, LOW])
    if side > 0:
        return [o + [-0.08, 0.17], o + [0.12, 0.17], pre]
    return [np.array([o[0] - 0.08, LOW]), pre]


def demonstrate(seed, side):
    """The scripted demonstrator: through the waypoints, then push to the mark and hold."""
    task, images, states, actions = Task(seed), [], [], []
    route, finish = waypoints(task, side), task.target - 0.07
    for _ in range(STEPS):
        image, state = task.observe()
        while route and np.linalg.norm(route[0] - state[:2]) < 0.03:
            route.pop(0)
        goal = route[0] if route else np.array([finish, LOW])
        v = 4.0 * (goal - state[:2])
        v *= min(1.0, SPEED / max(np.linalg.norm(v), 1e-9))
        images.append(image)
        states.append(state)
        actions.append(v)
        task.act(v)
    return task, np.stack(images), np.stack(states), np.array(actions, np.float32)
