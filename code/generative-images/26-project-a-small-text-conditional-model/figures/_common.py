"""Puts the chapter's steps (and through them chapters 21 and 18) on the path; OUT is the
chapter's figdata directory; table() reads a captured output."""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
import s04_denoiser  # noqa: E402, F401


def table(step, pattern):
    return re.findall(pattern, (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8"))


def tile(images, scale=2):
    """(n, 3, 32, 32) in [0, 1] -> one row of uint8 tiles, 4 white pixels apart."""
    tiles = [np.kron((255 * im.permute(1, 2, 0).numpy()).round().astype(np.uint8),
                     np.ones((scale, scale, 1), np.uint8)) for im in images]
    gap = np.full((32 * scale, 4, 3), 255, np.uint8)
    return np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], axis=1)
