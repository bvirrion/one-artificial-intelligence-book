"""The project's acceptance test, fixed before the first run: the held-out view from above at
BAR dB or better, after at most BUDGET seconds of training on one CPU thread, from a held-out
camera list whose digest is FROZEN."""
import hashlib

import numpy as np
from roomnerf import held_out, psnr, render, views

BAR, BUDGET = 27.0, 600.0
FROZEN = "d771fb35615f"


def digest(cams):
    """The first 12 hex digits of the sha256 of every camera's K, R, t and size."""
    h = hashlib.sha256()
    for c in cams:
        for a in (c.K, c.R, c.t, np.asarray(c.size, float)):
            h.update(np.round(np.asarray(a, float), 9).tobytes())
    return h.hexdigest()[:12]


def check(model, seconds):
    """PSNR of the held-out view from above, and whether the run passes; raises if the
    held-out cameras have changed since the test was written."""
    above = held_out()["above"]
    if digest(above) != FROZEN:
        raise RuntimeError(f"held-out cameras changed: {digest(above)} is not {FROZEN}")
    score = psnr(render(model, above[0], getattr(model, "grid", None)), views(above)[0])
    return score, score >= BAR and seconds <= BUDGET
