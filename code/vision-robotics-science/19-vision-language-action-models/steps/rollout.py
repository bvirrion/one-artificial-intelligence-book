"""Tests of a trained model, kept out of vla.py so that changing them retrains nothing.

    episodes(model, pairs, arm="arm2", n=20, near=False, blank=False) -> list of Episode
    rate(episodes, pairs=None) -> share of successes;  per_pair(episodes) -> {pair: share}
    Episode: .pair .scene .scene_seed .success .moved_most (colour, direction) .nearest
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pushworld  # noqa: E402
import vla  # noqa: E402


@dataclass
class Episode:
    pair: tuple
    scene_seed: int
    scene: pushworld.Scene
    start: np.ndarray = field(init=False)

    def __post_init__(self):
        self.start = self.scene.hand()

    @property
    def success(self):
        return self.scene.success()

    @property
    def moved_most(self):
        """The colour of the block that moved furthest, and the direction closest to its move;
        ("none", "") if no block moved 2 cm."""
        moved = self.scene.moved()
        k = int(np.linalg.norm(moved, axis=1).argmax())
        if np.linalg.norm(moved[k]) < pushworld.SIDE:
            return "none", ""
        way = max(pushworld.DIRECTIONS, key=lambda d: moved[k] @ pushworld.DIRECTIONS[d])
        return pushworld.COLOURS[k], way

    @property
    def nearest(self):
        """The colour of the block nearest to the hand's start."""
        gaps = np.linalg.norm(self.scene.start_blocks - self.start, axis=1)
        return pushworld.COLOURS[int(gaps.argmin())]


def episodes(model, pairs, arm="arm2", n=20, near=False, blank=False, seed=100_000):
    """n test scenes per pair, all run together for pushworld.STEPS decisions."""
    a = vla.ARMS[arm]
    runs = []
    for p in pairs:
        for k in range(n):
            s = seed + 100 * vla.PAIRS.index(p) + k
            runs.append(Episode(p, s, pushworld.Scene(s, *p, a, near)))
    words = [[vla.BLANK] * 5 if blank else vla.word_ids(pushworld.instruction(*r.pair))
             for r in runs]
    arms = [a.n - 2] * len(runs)
    g = torch.Generator().manual_seed(0)
    for _ in range(pushworld.STEPS):
        images = np.stack([r.scene.image() for r in runs])
        states = np.stack([vla.padded(r.scene.state(), a.n) for r in runs])
        actions = model.act(images, states, words, arms, g)
        for r, action in zip(runs, actions, strict=True):
            r.scene.move(action)
    return runs


def rate(runs, pairs=None):
    return float(np.mean([r.success for r in runs if pairs is None or r.pair in pairs]))


def per_pair(runs):
    return {p: rate(runs, [p]) for p in dict.fromkeys(r.pair for r in runs)}
