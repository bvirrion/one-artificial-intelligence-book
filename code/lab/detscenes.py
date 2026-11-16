"""Generated 2D scenes for detection, segmentation and tracking: Book 14, chapters 2 to 6.

A scene is a 64 x 64 RGB image of 1 to 4 flat shapes (circle, square, triangle, cross) in a few colours on a plain
or textured background, with the truth for every object: its box (x0, y0, x1, y1) in pixels around its visible
pixels, its class (the shape), its mask, and a depth map of layers (nearer objects are drawn on top). A clip is a
sequence of frames of balls that move and bounce, with their identities. Everything is drawn from a seed.
"""
from dataclasses import dataclass, field

import numpy as np

SHAPES = ("circle", "square", "triangle", "cross")
COLOURS = {"red": (0.85, 0.2, 0.2), "green": (0.2, 0.7, 0.25), "blue": (0.2, 0.35, 0.85),
           "grey": (0.58, 0.58, 0.56)}
DEFAULT_COLOURS = ("red", "green", "blue")
SUB = 4  # sub-samples per pixel along each axis, for anti-aliased edges


def coverage(shape, cx, cy, r, size):
    """Fraction of each pixel (size x size) inside the shape centred at (cx, cy) with half-extent r."""
    s = (np.arange(size * SUB) + 0.5) / SUB
    dx, dy = s[None, :] - cx, s[:, None] - cy
    if shape == "circle":
        inside = dx**2 + dy**2 <= r**2
    elif shape == "square":
        inside = np.maximum(np.abs(dx), np.abs(dy)) <= 0.85 * r
    elif shape == "triangle":
        inside = (dy >= -r) & (dy <= 0.8 * r) & (np.abs(dx) <= (dy + r) / 1.8)
    elif shape == "cross":
        inside = ((np.abs(dx) <= r / 3) & (np.abs(dy) <= r)) | ((np.abs(dy) <= r / 3) & (np.abs(dx) <= r))
    else:
        raise ValueError(shape)
    return inside.reshape(size, SUB, size, SUB).mean((1, 3))


def background(rng, size, kind):
    """A plain grey, a grey of a given brightness (a float), or a smooth texture."""
    if isinstance(kind, (int, float)):
        return np.full((3, size, size), float(kind))
    if kind == "plain":
        return np.full((3, size, size), 0.5)
    if kind != "texture":
        raise ValueError(kind)
    y, x = np.mgrid[0:size, 0:size] / size
    field_ = np.zeros((size, size))
    for _ in range(6):
        fx, fy = rng.uniform(-6, 6, 2)
        field_ += np.cos(2 * np.pi * (fx * x + fy * y) + rng.uniform(0, 2 * np.pi))
    field_ = 0.5 + 0.07 * field_
    tint = rng.uniform(-0.04, 0.04, 3)
    return np.clip(field_[None] + tint[:, None, None], 0, 1)


def box_of(mask):
    """(x0, y0, x1, y1) around the True pixels of a mask, pixel edges included."""
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


@dataclass
class Scene:
    image: np.ndarray                 # (3, H, W) float32 in [0, 1]
    boxes: np.ndarray                 # (n, 4) float32, x0, y0, x1, y1 around the visible pixels
    labels: np.ndarray                # (n,) int64, an index into SHAPES
    masks: np.ndarray                 # (n, H, W) bool, visible pixels of each object
    depth: np.ndarray                 # (H, W) float32, the layer seen at each pixel; background 10
    meta: list = field(default_factory=list)   # per object: shape, colour, radius, occluded share
    background: str = "texture"


def make_scene(seed, size=64, n_objects=(1, 4), radii=(4.0, 12.0), colours=DEFAULT_COLOURS,
               shapes=SHAPES, background_kind="texture", max_overlap=0.3, noise=0.02):
    """One scene. n_objects and radii are inclusive ranges; objects whose boxes overlap another's by more than
    max_overlap (IoU) are redrawn, up to 50 tries, then dropped. Later objects are nearer and drawn on top."""
    rng = np.random.default_rng(seed)
    image = background(rng, size, background_kind)
    n = rng.integers(n_objects[0], n_objects[1] + 1)
    placed = []
    for _ in range(n):
        for _ in range(50):
            r = rng.uniform(*radii)
            cx, cy = rng.uniform(r, size - r, 2)
            box = np.array([cx - r, cy - r, cx + r, cy + r])
            if all(_iou(box, other[4]) <= max_overlap for other in placed):
                placed.append((rng.integers(len(shapes)), rng.choice(colours), r, (cx, cy), box))
                break
    depth = np.full((size, size), 10.0, np.float32)
    alphas, metas = [], []
    for k, (s, colour, r, (cx, cy), _) in enumerate(placed):
        a = coverage(shapes[s], cx, cy, r, size)
        rgb = np.array(COLOURS[colour])[:, None, None]
        image = image * (1 - a) + rgb * a
        layer = 9.0 - k
        depth = np.where(a >= 0.5, layer, depth)
        alphas.append(a)
        metas.append({"shape": shapes[s], "colour": str(colour), "radius": float(r)})
    image = np.clip(image + rng.normal(0, noise, image.shape), 0, 1).astype(np.float32)
    masks, keep = [], []
    for k, a in enumerate(alphas):
        full = a >= 0.5
        visible = full & (depth == 9.0 - k)
        metas[k]["occluded"] = float(1 - visible.sum() / max(full.sum(), 1))
        if visible.any():
            masks.append(visible)
            keep.append(k)
    masks = np.array(masks, bool).reshape(-1, size, size)
    boxes = np.array([box_of(m) for m in masks], np.float32).reshape(-1, 4)
    labels = np.array([SHAPES.index(shapes[placed[k][0]]) for k in keep], np.int64)
    return Scene(image, boxes, labels, masks, depth, [metas[k] for k in keep], str(background_kind))


def _iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def make_scenes(n, seed, **knobs):
    """n scenes; scene i is make_scene(seed * 1_000_003 + i, **knobs), so any one can be redrawn alone."""
    return [make_scene(seed * 1_000_003 + i, **knobs) for i in range(n)]


def images(scenes):
    """The scenes' images stacked: (n, 3, H, W) float32."""
    return np.stack([s.image for s in scenes])


@dataclass
class Clip:
    frames: np.ndarray    # (F, 3, H, W) float32
    boxes: np.ndarray     # (F, n, 4) float32, each ball's full box (also when partly hidden)
    centres: np.ndarray   # (F, n, 2) float32
    ids: np.ndarray       # (n,) int64, the identity of each column
    visible: np.ndarray   # (F, n) float32, share of each ball's pixels not hidden by a nearer ball


def make_clip(seed, frames=60, size=64, n_objects=3, motion="constant", radius=4.0, speed=(0.8, 1.6),
              colour="red", background_kind="plain", turn_every=15, noise=0.02):
    """Balls of one colour moving in straight lines and bouncing off the borders ("constant"), or also turning
    by 60 to 120 degrees every turn_every frames ("turns"). Ball k is nearer than ball k - 1."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(radius, size - radius, (n_objects, 2))
    angle = rng.uniform(0, 2 * np.pi, n_objects)
    vel = rng.uniform(*speed, n_objects)[:, None] * np.stack([np.cos(angle), np.sin(angle)], 1)
    back = background(rng, size, background_kind)
    rgb = np.array(COLOURS[colour])[:, None, None]
    out = np.zeros((frames, 3, size, size), np.float32)
    boxes = np.zeros((frames, n_objects, 4), np.float32)
    centres = np.zeros((frames, n_objects, 2), np.float32)
    visible = np.zeros((frames, n_objects), np.float32)
    for f in range(frames):
        if motion == "turns" and f > 0 and f % turn_every == 0:
            turn = rng.uniform(np.pi / 3, 2 * np.pi / 3, n_objects) * rng.choice([-1, 1], n_objects)
            c, s = np.cos(turn), np.sin(turn)
            vel = np.stack([c * vel[:, 0] - s * vel[:, 1], s * vel[:, 0] + c * vel[:, 1]], 1)
        elif motion not in ("constant", "turns"):
            raise ValueError(motion)
        image = back.copy()
        full, owner = [], np.full((size, size), -1)
        for k in range(n_objects):
            a = coverage("circle", pos[k, 0], pos[k, 1], radius, size)
            image = image * (1 - a) + rgb * a
            full.append(a >= 0.5)
            owner = np.where(a >= 0.5, k, owner)
        for k in range(n_objects):
            visible[f, k] = (owner == k).sum() / max(full[k].sum(), 1)
        out[f] = np.clip(image + rng.normal(0, noise, image.shape), 0, 1)
        centres[f] = pos
        boxes[f] = np.concatenate([pos - radius, pos + radius], 1)
        pos = pos + vel
        for d in range(2):  # bounce off the borders
            low, high = pos[:, d] < radius, pos[:, d] > size - radius
            pos[low, d] = 2 * radius - pos[low, d]
            pos[high, d] = 2 * (size - radius) - pos[high, d]
            vel[low | high, d] *= -1
    return Clip(out, boxes, centres, np.arange(n_objects), visible)
