"""Image and table: the first eight new test scenes, each with one question, the model's answer
and the true one (grid.png, grid.csv)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from common import FEATURES, QAS, TEST  # noqa: E402
from tiny import answer, load  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model, tok, _ = load("stage2")
picks = [(i, *QAS[i][i % len(QAS[i])][1:]) for i in range(8)]
said = answer(model, tok, FEATURES[:8], [q for _, q, _ in picks])
S, GAP = 4 * 32, 8
canvas = np.full((S, 8 * (S + GAP) - GAP, 3), 255, dtype=np.uint8)
for c in range(8):
    big = (255 * TEST.images[c].numpy()).astype(np.uint8).transpose(1, 2, 0)
    canvas[:, c * (S + GAP):c * (S + GAP) + S] = big.repeat(4, axis=0).repeat(4, axis=1)
Image.fromarray(canvas).save(OUT / "grid.png")
with open(OUT / "grid.csv", "w", encoding="utf8") as f:
    f.write("scene,question,answer,truth\n")
    for (i, q, a), s in zip(picks, said, strict=True):
        f.write(f"{i + 1},{q},{s},{a}\n")
