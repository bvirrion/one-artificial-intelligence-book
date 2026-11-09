"""Exercise 1: three images' tokens at 28-pixel patches as sent, and after the downscale of the chapter's dated box:
the largest size of the same aspect ratio whose long edge and token count both fit the tier's limits."""
import math

TIERS = {"standard": (1568, 1568), "high-resolution": (2576, 4784)}  # long edge (px), tokens


def tokens(w, h, patch=28):
    return math.ceil(w / patch) * math.ceil(h / patch)


def fit(w, h, edge, limit):  # shrink the long edge one pixel at a time until both limits hold
    for long in range(min(max(w, h), edge), 0, -1):
        s = long / max(w, h)
        nw, nh = (long, math.floor(h * s)) if w >= h else (math.floor(w * s), long)
        if tokens(nw, nh) <= limit:
            return nw, nh
    raise ValueError("no size fits")


for w, h in ((1000, 1000), (1920, 1080), (3840, 2160)):
    cells = [f"as sent {tokens(w, h):6,}"]
    for name, (edge, limit) in TIERS.items():
        nw, nh = fit(w, h, edge, limit)
        cells.append(f"{name} {nw} x {nh}: {tokens(nw, nh):5,}")
    print(f"{w:4} x {h:<4}: " + "; ".join(cells))
