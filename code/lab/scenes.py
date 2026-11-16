"""Captioned scenes of coloured shapes, and a program that grades an image against a caption
(Book 12, ch. 19-26; Book 13 builds scene_qa on it).

A scene is one or two non-overlapping objects on a dark background, size x size RGB in [0, 1].
Each object has a shape (lab.images.SHAPES), a colour (COLOURS), a size ("small", "large") and a
centre. Captions come from a fixed grammar:
  one object:   "a large red disc at the top left"
  two objects:  "a small blue square left of a large yellow cross"
Every scene is drawn from numpy's generator seeded by seed, so a seed is a data set.
check_caption reads an image back with no learned part: it finds the coloured blobs, names
their colour, shape and size by matching rendered templates, and checks each claim of the
caption. It is the grader of the book's text-to-image chapters, and it says so in print.
"""
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage

from lab.images import SHAPES

COLOURS = {"red": (0.90, 0.16, 0.14), "green": (0.18, 0.74, 0.22), "blue": (0.20, 0.36, 0.96),
           "yellow": (0.95, 0.85, 0.16), "purple": (0.62, 0.26, 0.82), "cyan": (0.18, 0.80, 0.84)}
BACKGROUND = (0.10, 0.10, 0.12)
SIZES = ("small", "large")
POSITIONS = ("top left", "top", "top right", "left", "centre", "right", "bottom left", "bottom",
             "bottom right")  # the 3 x 3 cells, row by row
RELATIONS = ("left of", "right of", "above", "below")
VOCAB = ("<pad>", "a", "at", "the", "of", "above", "below", "left", "right", "top", "bottom",
         "centre") + SIZES + tuple(COLOURS) + SHAPES


@dataclass(frozen=True)
class Obj:
    shape: str
    colour: str
    size: str
    centre: tuple  # (row, col) in pixels, floats
    radius: float  # half the side of the bounding box, pixels

    @property
    def box(self):
        """(row0, col0, row1, col1) in pixels."""
        r, c = self.centre
        return (r - self.radius, c - self.radius, r + self.radius, c + self.radius)


@dataclass
class Scenes:
    images: torch.Tensor  # (n, 3, size, size) float32 in [0, 1]
    captions: list
    objects: list  # list of lists of Obj


def radius_range(size_word, size=32):
    """The radii (pixels) a "small" or a "large" object is drawn with."""
    lo, hi = {"small": (3.0, 4.5), "large": (6.0, 8.0)}[size_word]
    return lo * size / 32, hi * size / 32


def shape_mask(shape, centre, radius, size, supersample=4):
    """The fraction of each pixel the shape covers -> (size, size) float, by supersampling."""
    n = size * supersample
    row, col = (np.mgrid[0:n, 0:n] + 0.5) / supersample - 0.5
    dr, dc = row - centre[0], col - centre[1]
    if shape == "square":
        m = (np.abs(dr) <= radius) & (np.abs(dc) <= radius)
    elif shape == "disc":
        m = dr ** 2 + dc ** 2 <= radius ** 2
    elif shape == "triangle":  # apex up, as lab.images draws it
        m = (np.abs(dc) <= (dr + radius) / 2) & (np.abs(dr) <= radius)
    elif shape == "cross":
        arm = max(1.0, radius / 3)
        m = ((np.abs(dr) <= arm) & (np.abs(dc) <= radius)) | ((np.abs(dc) <= arm) &
                                                              (np.abs(dr) <= radius))
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return m.reshape(size, supersample, size, supersample).mean(axis=(1, 3))


def render(objects, size=32):
    """The image (3, size, size) of a list of objects, float32 in [0, 1]."""
    img = np.empty((3, size, size))
    img[:] = np.asarray(BACKGROUND)[:, None, None]
    for o in objects:
        cover = shape_mask(o.shape, o.centre, o.radius, size)
        img = img * (1 - cover) + np.asarray(COLOURS[o.colour])[:, None, None] * cover
    return torch.from_numpy(img.astype(np.float32))


def cell(centre, size=32):
    """The POSITIONS word for a centre."""
    r, c = (min(2, int(v * 3 / size)) for v in centre)
    return POSITIONS[3 * r + c]


def relation(a, b):
    """The RELATIONS phrase for "a ... b", from the axis on which the centres differ most."""
    dr, dc = b.centre[0] - a.centre[0], b.centre[1] - a.centre[1]
    if abs(dc) >= abs(dr):
        return "left of" if dc > 0 else "right of"
    return "above" if dr > 0 else "below"


def caption_of(objects, size=32):
    def noun(o):
        return f"a {o.size} {o.colour} {o.shape}"
    if len(objects) == 1:
        return f"{noun(objects[0])} at the {cell(objects[0].centre, size)}"
    a, b = objects
    return f"{noun(a)} {relation(a, b)} {noun(b)}"


def _unambiguous(objects, size):
    if len(objects) == 1:  # the centre is not on a cell border
        return all(abs(v * 3 / size - round(v * 3 / size)) > 0.12 for v in objects[0].centre)
    a, b = objects
    dr, dc = abs(b.centre[0] - a.centre[0]), abs(b.centre[1] - a.centre[1])
    return max(dr, dc) >= 1.5 * min(dr, dc) + size / 8


def _overlap(a, b, gap):
    ra, rb = a.box, b.box
    return not (ra[2] + gap < rb[0] or rb[2] + gap < ra[0] or ra[3] + gap < rb[1] or
                rb[3] + gap < ra[1])


def make_scene(rng, size=32, objects=(1, 2), exclude=(), only=None):
    """One scene's objects, drawn from the numpy generator rng; see make_scenes."""
    n = int(rng.integers(objects[0], objects[-1] + 1))
    while True:
        objs = []
        for _ in range(n):
            while True:
                shape = SHAPES[rng.integers(len(SHAPES))]
                colour = tuple(COLOURS)[rng.integers(len(COLOURS))]
                pair = (colour, shape)
                if pair not in exclude and (only is None or pair in only):
                    break
            size_word = SIZES[rng.integers(2)]
            radius = rng.uniform(*radius_range(size_word, size))
            centre = tuple(rng.uniform(radius + 1, size - radius - 1, 2))
            objs.append(Obj(shape, colour, size_word, centre, float(radius)))
        if len(objs) == 2 and _overlap(objs[0], objs[1], 1.5):
            continue
        if _unambiguous(objs, size):
            return objs


def make_scenes(n, seed, size=32, objects=(1, 2), exclude=(), only=None):
    """n scenes with between objects[0] and objects[-1] objects each.

    exclude: (colour, shape) pairs never drawn; only: if given, the pairs drawn from. Together
    they make held-out combinations: train with exclude=S, test with only=S.
    """
    rng = np.random.default_rng(seed)
    objs = [make_scene(rng, size, objects, set(exclude), None if only is None else set(only))
            for _ in range(n)]
    images = torch.stack([render(o, size) for o in objs]) if n else torch.zeros(0, 3, size, size)
    return Scenes(images, [caption_of(o, size) for o in objs], objs)


def layout_map(objects, size=32):
    """A label per pixel (size, size) long: 0 for the background, 1 + the SHAPES index of the
    object covering at least half of the pixel."""
    out = torch.zeros(size, size, dtype=torch.long)
    for o in objects:
        out[torch.from_numpy(shape_mask(o.shape, o.centre, o.radius, size) >= 0.5)] = \
            1 + SHAPES.index(o.shape)
    return out


def outline_map(objects, size=32):
    """A sketch (1, size, size) float: 1 on the pixels at the edge of each object's mask."""
    edge = np.zeros((size, size), dtype=bool)
    for o in objects:
        m = shape_mask(o.shape, o.centre, o.radius, size) >= 0.5
        edge |= m & ~ndimage.binary_erosion(m)
    return torch.from_numpy(edge.astype(np.float32))[None]


def encode_captions(captions, length=None):
    """(ids (n, L) long, mask (n, L) bool) with VOCAB ids; L is the longest caption or length."""
    words = [c.split() for c in captions]
    L = length or max(len(w) for w in words)
    ids = torch.zeros(len(words), L, dtype=torch.long)
    for i, w in enumerate(words):
        if len(w) > L:
            raise ValueError(f"caption longer than {L} words: {captions[i]!r}")
        ids[i, :len(w)] = torch.tensor([VOCAB.index(x) for x in w])
    return ids, ids != 0


def decode_ids(ids):
    return [" ".join(VOCAB[i] for i in row.tolist() if i) for row in ids]


def parse_caption(caption):
    """{"objects": [{"size", "colour", "shape"}, ...], "where": cell or None, "relation": phrase
    or None}. Raises ValueError on a caption outside the grammar."""
    w = caption.split()

    def noun(words):
        if len(words) < 4 or words[0] != "a" or words[1] not in SIZES or \
                words[2] not in COLOURS or words[3] not in SHAPES:
            raise ValueError(f"not a caption of the grammar: {caption!r}")
        return {"size": words[1], "colour": words[2], "shape": words[3]}
    first = noun(w[:4])
    rest = " ".join(w[4:])
    if rest.startswith("at the ") and rest[7:] in POSITIONS:
        return {"objects": [first], "where": rest[7:], "relation": None}
    for rel in RELATIONS:
        if rest.startswith(rel + " "):
            tail = rest[len(rel) + 1:].split()
            if len(tail) == 4:
                return {"objects": [first, noun(tail)], "where": None, "relation": rel}
    raise ValueError(f"not a caption of the grammar: {caption!r}")


def find_objects(image, min_pixels=4, threshold=0.25):
    """The coloured blobs of an image (3, size, size), read with no learned part.

    A pixel is foreground if it is further than threshold from the background colour; blobs
    are 8-connected components of at least min_pixels. Each blob gets the palette colour
    nearest the median of its strongest pixels; then its coverage of each pixel (how far the pixel has moved from the
    background towards that colour) is matched against rendered templates of every shape at
    radii around its extent, by soft intersection over union. The best template gives the
    shape and the radius, and the radius the size word. Returns a list of Obj, largest first.
    """
    img = image.detach().double().clamp(0, 1).numpy()
    size = img.shape[-1]
    bg = np.asarray(BACKGROUND)[:, None, None]
    dist = np.sqrt(((img - bg) ** 2).sum(0))
    fg = dist > threshold
    labels, count = ndimage.label(fg, structure=np.ones((3, 3)))
    names, palette = list(COLOURS), np.asarray(list(COLOURS.values()))
    small, large = radius_range("small", size)[1], radius_range("large", size)[0]
    found = []
    for lab in range(1, count + 1):
        m = labels == lab
        if m.sum() < min_pixels:
            continue
        core = m & (dist >= 0.8 * dist[m].max())  # edge pixels are mixed with the background
        rgb = np.median(img[:, core], axis=1)
        colour = names[int(((palette - rgb) ** 2).sum(1).argmin())]
        direction = palette[names.index(colour)][:, None, None] - bg
        alpha = ((img - bg) * direction).sum(0) / (direction ** 2).sum()
        alpha = np.clip(alpha, 0, 1) * ndimage.binary_dilation(m, np.ones((3, 3)))
        rows, cols = np.nonzero(alpha > 0.1)  # faint pixels too: a small triangle's apex
        centre = ((rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2)
        extent = max(rows.max() - rows.min(), cols.max() - cols.min()) / 2 + 0.5
        best = (-1.0, None, None)
        for radius in np.linspace(extent - 1.5, extent + 0.5, 9):
            if radius <= 0.5:
                continue
            for shape in SHAPES:
                t = shape_mask(shape, centre, radius, size)
                iou = np.minimum(t, alpha).sum() / max(1e-9, np.maximum(t, alpha).sum())
                if iou > best[0]:
                    best = (iou, shape, float(radius))
        _, shape, radius = best
        size_word = "small" if radius < (small + large) / 2 else "large"
        found.append((int(m.sum()), Obj(shape, colour, size_word,
                                        (float(centre[0]), float(centre[1])), radius)))
    return [o for _, o in sorted(found, key=lambda p: -p[0])]


def check_caption(image, caption):
    """Grade an image against a caption, claim by claim -> dict of booleans plus "found".

    count: as many blobs as objects; colour: each object's colour is present; shape: each has a
    blob of its colour and shape; size: that blob has its size; place: the one object is in its
    cell, or the two matched blobs stand in the stated relation; all: every claim holds.
    """
    spec = parse_caption(caption)
    size = image.shape[-1]
    found = find_objects(image)
    matched = []
    for want in spec["objects"]:
        same_colour = [o for o in found if o.colour == want["colour"] and o not in matched]
        same_shape = [o for o in same_colour if o.shape == want["shape"]]
        same_size = [o for o in same_shape if o.size == want["size"]]
        pick = (same_size or same_shape or same_colour or [None])[0]
        matched.append(pick)
    res = {"count": len(found) == len(spec["objects"]),
           "colour": all(any(o.colour == w["colour"] for o in found) for w in spec["objects"]),
           "shape": all(m is not None and m.shape == w["shape"]
                        for m, w in zip(matched, spec["objects"], strict=True)),
           "size": all(m is not None and m.shape == w["shape"] and m.size == w["size"]
                       for m, w in zip(matched, spec["objects"], strict=True))}
    if spec["where"] is not None:
        res["place"] = matched[0] is not None and cell(matched[0].centre, size) == spec["where"]
    else:  # two objects the caption cannot tell apart may be matched either way round
        a, b = matched
        twins = spec["objects"][0] == spec["objects"][1]
        res["place"] = a is not None and b is not None and (
            relation(a, b) == spec["relation"] or (twins and relation(b, a) == spec["relation"]))
    res["all"] = all(res.values())
    res["found"] = found
    return res


def grade(images, captions):
    """The share of images passing each claim of check_caption -> dict of floats."""
    keys = ("count", "colour", "shape", "size", "place", "all")
    rows = [check_caption(im, c) for im, c in zip(images, captions, strict=True)]
    return {k: sum(r[k] for r in rows) / max(1, len(rows)) for k in keys}
