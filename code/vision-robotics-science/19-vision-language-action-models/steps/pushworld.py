"""Chapter 19's task, seen from above: an arm of lab/arm.py over a table with four coloured
blocks, told in words which block to push and which way. The arm is kinematic. An action is a
hand velocity, at most 0.3 m/s along each axis, and a height, up or down, held for 0.1 s; the
arm's controller turns the velocity into joint speeds. A hand that is down pushes any block it
touches out of its way; a hand that is up passes over them.

    COLOURS, DIRECTIONS, WORDS; instruction(colour, direction) -> list of words
    Scene(seed, colour, direction, arm=ARM2, near=False): .image() .state() .move(action)
        .success()     demonstrate(...) -> scene, images, states, actions
"""
import numpy as np
from lab.arm import PlanarArm

COLOURS = ("red", "green", "blue", "yellow")
DIRECTIONS = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, 1.0), "down": (0.0, -1.0)}
WORDS = ("push", "the", *COLOURS, "block", *DIRECTIONS)
RGB = {"red": (0.9, 0.15, 0.1), "green": (0.1, 0.75, 0.2), "blue": (0.15, 0.3, 0.95),
       "yellow": (0.95, 0.85, 0.1)}
ARM2 = PlanarArm(lengths=(0.6, 0.5))
ARM3 = PlanarArm(lengths=(0.45, 0.35, 0.3), masses=(1.0, 0.8, 0.6))
DT, STEPS, SPEED = 0.1, 50, 1.0           # s a decision; decisions an episode; rad/s at most
REACH = 0.3                               # m/s: the largest hand velocity along an axis
HAND, BLOCK = 0.03, 0.035                 # radii, m
GOAL, SIDE = 0.08, 0.02                   # push at least 8 cm; move the others less than 2 cm
WINDOW = (0.25, 0.95, -0.35, 0.35)        # x0, x1, y0, y1 of the picture, m


def reach(arm, hand, rng, tries=20):
    """Joint angles that put the hand at `hand`, by Newton steps on the Jacobian's
    pseudo-inverse from a random guess; None if out of reach."""
    q = rng.uniform(-0.9, 0.9, arm.n) + np.r_[0.0, np.full(arm.n - 1, 0.9)]
    for _ in range(tries):
        q = q + np.linalg.pinv(arm.jacobian(q)) @ (hand - arm.fk(q))
    return q if np.linalg.norm(arm.fk(q) - hand) < 1e-6 else None


def instruction(colour, direction):
    return ["push", "the", colour, "block", direction]


class Scene:
    def __init__(self, seed, colour, direction, arm=ARM2, near=False):
        rng = np.random.default_rng(seed)
        self.arm, self.colour, self.direction = arm, colour, direction
        while True:                                       # four blocks, 17 cm apart
            blocks = rng.uniform([0.42, -0.2], [0.78, 0.2], (4, 2))
            gaps = np.linalg.norm(blocks[:, None] - blocks[None], axis=-1) + np.eye(4)
            if gaps.min() > 0.17:
                break
        self.blocks, self.start_blocks = blocks, blocks.copy()
        target = blocks[COLOURS.index(colour)]
        x0, x1, y0, y1 = WINDOW
        while True:                                       # a hand start clear of the blocks
            hand = target + rng.uniform(-0.2, 0.2, 2) if near else \
                rng.uniform([x0 + 0.05, y0 + 0.05], [x1 - 0.05, y1 - 0.05])
            clear = np.linalg.norm(blocks - hand, axis=1).min() > 0.1
            q = reach(arm, hand, rng)
            if clear and q is not None and (not near or np.linalg.norm(hand - target) < 0.2):
                break
        self.q, self.down, self.pushed = q, False, 0.0

    def hand(self):
        return self.arm.fk(self.q)

    def state(self):
        """What the arm knows of itself: its angles, its hand's place (from the angles), its
        height, and how far it has pushed, each scaled to about [-1, 1]."""
        x, y = (self.hand() - (0.6, 0.0)) / 0.3
        rest = [x, y, float(self.down), self.pushed / 0.1]
        return np.concatenate([np.cos(self.q), np.sin(self.q), rest]).astype(np.float32)

    def move(self, action):
        """action = (x, y, height) in [-1, 1]: a hand velocity over REACH, and the hand down
        if height > 0. Joint speeds come from the Jacobian's pseudo-inverse, scaled down
        together if one would pass SPEED."""
        velocity = np.clip(action[:2], -1, 1) * REACH
        speeds = np.linalg.pinv(self.arm.jacobian(self.q)) @ velocity
        before, self.down = self.hand(), bool(action[2] > 0)
        self.q = self.q + speeds * min(1.0, SPEED / max(np.abs(speeds).max(), 1e-9)) * DT
        hand = self.hand()
        if not self.down:
            return
        self.pushed += float(np.linalg.norm(hand - before))
        for b in self.blocks:                       # push touching blocks out of the way
            gap = b - hand
            d = np.linalg.norm(gap)
            if d < HAND + BLOCK:
                b[:] = hand + gap / max(d, 1e-9) * (HAND + BLOCK)

    def moved(self):
        return self.blocks - self.start_blocks

    def success(self):
        moved, k = self.moved(), COLOURS.index(self.colour)
        along = moved[k] @ np.array(DIRECTIONS[self.direction])
        others = np.delete(np.linalg.norm(moved, axis=1), k)
        return bool(along >= GOAL and others.max() < SIDE)

    def image(self, size=32):
        x0, x1, y0, y1 = WINDOW
        xs = x0 + (np.arange(size) + 0.5) / size * (x1 - x0)
        ys = y1 - (np.arange(size) + 0.5) / size * (y1 - y0)
        px, py = np.meshgrid(xs, ys)
        image = np.full((size, size, 3), 0.55)
        joints = self.arm.joints(self.q)
        for a, b in zip(joints[:-1], joints[1:], strict=True):    # links, under the blocks
            t = np.clip(((px - a[0]) * (b[0] - a[0]) + (py - a[1]) * (b[1] - a[1]))
                        / ((b - a) @ (b - a)), 0, 1)
            image[np.hypot(px - a[0] - t * (b[0] - a[0]), py - a[1] - t * (b[1] - a[1]))
                  < 0.012] = 0.35
        for colour, b in zip(COLOURS, self.blocks, strict=True):
            image[(np.abs(px - b[0]) < BLOCK) & (np.abs(py - b[1]) < BLOCK)] = RGB[colour]
        hand = self.hand()
        image[np.hypot(px - hand[0], py - hand[1]) < HAND] = 1.0 if self.down else 0.8
        return (image.transpose(2, 0, 1) * 255).round().astype(np.uint8)


def demonstrate(seed, colour, direction, arm=ARM2, near=False):
    """The scripted demonstrator: up, straight to a point behind the block; down within 3 cm
    of it; 14 cm of pushing at 15 cm/s, steering onto the block's centre line; up; still."""
    scene = Scene(seed, colour, direction, arm, near)
    d, target = np.array(DIRECTIONS[direction]), COLOURS.index(colour)
    side = np.array([-d[1], d[0]])
    images, states, actions = [], [], []
    for _ in range(STEPS):
        hand, block = scene.hand(), scene.blocks[target]
        behind = block - d * (HAND + BLOCK + 0.03)
        if scene.pushed >= 0.14:
            v, height = np.zeros(2), -1.0                          # done: up and still
        elif scene.down or np.linalg.norm(behind - hand) < 0.03:
            v = d * 0.15 + side * np.clip((block - hand) @ side * 3, -0.15, 0.15)
            height = 1.0                                           # down and pushing
        else:
            v = (behind - hand) * 4                                # up, to behind the block
            v, height = v * min(1.0, REACH / np.linalg.norm(v)), -1.0
        action = (*np.clip(v / REACH, -1, 1), height)
        images.append(scene.image())
        states.append(scene.state())
        actions.append(action)
        scene.move(np.array(action))
    return scene, np.stack(images), np.stack(states), np.array(actions, np.float32)
