"""Image: frames 0, 3, ..., 15 of the first clip drawn for each held-out caption (s05)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s02_data import UNSEEN  # noqa: E402
from s04_train import generate, load  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
vae, model, scale = load()
video = generate(vae, model, scale, [c for c in UNSEEN for _ in range(64)])[::64]  # (8, ...)
S, GAP, frames = 4 * 32, 8, range(0, 16, 3)
canvas = np.full((8 * (S + GAP) - GAP, 6 * (S + GAP) - GAP, 3), 255, dtype=np.uint8)
for r, clip in enumerate(video.numpy()):
    for c, f in enumerate(frames):
        big = clip[f].transpose(1, 2, 0).repeat(4, axis=0).repeat(4, axis=1)
        canvas[r * (S + GAP):r * (S + GAP) + S, c * (S + GAP):c * (S + GAP) + S] = big
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "grid.png")
print("grid.png", canvas.shape)
