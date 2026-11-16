"""Tiny videos of moving shapes (Book 13, Part I), made from a seed: no download.

A clip is F frames of C x H x W, float32 in [0, 1], on a black background: one to three coloured shapes
(lab.images.SHAPES) glide at constant velocity and bounce off the walls; an optional grey bar stands in
front of them, so that an object can disappear and come back. Each clip carries its ground truth: the
centre of every object in every frame, its masks, and a caption built from the first frame's motion.

    make_clip(seed, frames=16, size=32, objects=1) -> Clip(video (F, 3, H, W), tracks, masks, caption)
    make_clips(n, seed, **kw) -> (video (n, F, 3, H, W) tensor, captions, tracks (n, objects, F, 2) tensor)
"""
from dataclasses import dataclass

import numpy as np
import torch

from lab.images import SHAPES

COLOURS = {"red": (0.9, 0.15, 0.1), "green": (0.15, 0.8, 0.2), "blue": (0.2, 0.35, 0.95),
           "yellow": (0.95, 0.85, 0.1), "white": (0.92, 0.92, 0.92)}
DIRECTIONS = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1),
              "down and right": (1, 1), "down and left": (-1, 1), "up and right": (1, -1), "up and left": (-1, -1)}
OCCLUDER = (0.5, 0.5, 0.5)


@dataclass
class Clip:
    video: np.ndarray  # (F, 3, H, W) float32 in [0, 1]
    tracks: np.ndarray  # (objects, F, 2): (x, y) centre in pixels, x to the right, y down
    masks: np.ndarray  # (objects, F, H, W) bool: the whole shape, also where the bar hides it
    caption: str
    shapes: tuple  # (shape, colour, direction) per object
    bounced: tuple  # whether each object hit a wall


def shape_mask(shape: str, cx: float, cy: float, radius: float, size: int) -> np.ndarray:
    """A (size, size) bool mask of one shape centred at (cx, cy)."""
    row, col = np.mgrid[0:size, 0:size] + 0.5
    dx, dy = col - cx, row - cy
    if shape == "square":
        return (np.abs(dx) <= radius) & (np.abs(dy) <= radius)
    if shape == "disc":
        return dx**2 + dy**2 <= radius**2
    if shape == "triangle":  # apex up
        return (dy <= radius) & (dy >= -radius) & (np.abs(dx) <= (dy + radius) / 2)
    if shape == "cross":
        arm = radius / 3
        return ((np.abs(dx) <= arm) & (np.abs(dy) <= radius)) | ((np.abs(dy) <= arm) & (np.abs(dx) <= radius))
    raise ValueError(f"unknown shape {shape!r}; expected one of {SHAPES}")


def _bounce(start, velocity, frames, low, high):
    """Positions along one axis with reflection at low and high."""
    pos, out, v, hit = float(start), [float(start)], float(velocity), False
    for _ in range(frames - 1):
        pos += v
        if pos < low or pos > high:
            pos = 2 * (low if pos < low else high) - pos
            v, hit = -v, True
        out.append(pos)
    return np.array(out), hit


def make_clip(seed: int, frames: int = 16, size: int = 32, objects: int = 1, speed=(0.75, 1.75),
              radius=(3.0, 5.0), occluder: bool = False, noise: float = 0.0, shapes=SHAPES,
              colours=tuple(COLOURS), directions=None, starts=None) -> Clip:
    """One clip. Objects are drawn in order, later ones on top; the bar, if any, is on top of all.

    directions (one name of DIRECTIONS per object) and starts (one (x, y) per object) override the
    random draws, which are still made, so the other objects of a seed do not change."""
    rng = np.random.default_rng([17, seed])
    video = np.zeros((frames, 3, size, size), dtype=np.float32)
    tracks = np.zeros((objects, frames, 2), dtype=np.float32)
    masks = np.zeros((objects, frames, size, size), dtype=bool)
    described, bounced = [], []
    for o in range(objects):
        shape = shapes[rng.integers(len(shapes))]
        colour = colours[rng.integers(len(colours))]
        direction = list(DIRECTIONS)[rng.integers(len(DIRECTIONS))]
        direction = direction if directions is None else directions[o]
        r = rng.uniform(*radius)
        s = rng.uniform(*speed)
        ux, uy = DIRECTIONS[direction]
        norm = np.hypot(ux, uy)
        x0, y0 = rng.uniform(r + 1, size - r - 1, 2)
        x0, y0 = (x0, y0) if starts is None else starts[o]
        xs, hit_x = _bounce(x0, s * ux / norm, frames, r, size - r)
        ys, hit_y = _bounce(y0, s * uy / norm, frames, r, size - r)
        tracks[o, :, 0], tracks[o, :, 1] = xs, ys
        for f in range(frames):
            m = shape_mask(shape, xs[f], ys[f], r, size)
            masks[o, f] = m
            video[f][:, m] = np.array(COLOURS[colour], dtype=np.float32)[:, None]
        described.append((shape, colour, direction))
        bounced.append(bool(hit_x or hit_y))
    if occluder:
        left = int(rng.integers(size // 3, size - size // 3 - 6))
        video[:, :, :, left:left + 6] = np.array(OCCLUDER, dtype=np.float32)[None, :, None, None]
    if noise:
        video = np.clip(video + rng.normal(0, noise, video.shape).astype(np.float32), 0, 1)
    return Clip(video, tracks, masks, caption(described, bounced), tuple(described), tuple(bounced))


def caption(described, bounced=None) -> str:
    """"a red disc moves left and a blue cross moves down and bounces"."""
    bounced = bounced or (False,) * len(described)
    parts = [f"a {c} {s} moves {d}" + (" and bounces" if b else "")
             for (s, c, d), b in zip(described, bounced, strict=True)]
    return " and ".join(parts)


def make_clips(n: int, seed: int, **kw):
    """n clips with seeds seed * 100003 + i -> (video tensor (n, F, 3, H, W), captions, tracks tensor)."""
    clips = [make_clip(seed * 100003 + i, **kw) for i in range(n)]
    video = torch.from_numpy(np.stack([c.video for c in clips]))
    tracks = torch.from_numpy(np.stack([c.tracks for c in clips]))
    return video, [c.caption for c in clips], tracks
