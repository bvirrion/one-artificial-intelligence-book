"""Heatmap data: the cosine similarities of 8 test images (rows) against their 8 captions, for
an untrained model and for the trained one (s03, s04), one file each."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from common import SEEN  # noqa: E402
from lab import clip_small  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
models = {"untrained": clip_small.ClipModel().eval(), "trained": clip_small.clip_model()[0]}
for name, model in models.items():
    with torch.no_grad():
        sim = model.embed_images(SEEN.images[:8]) @ model.embed_texts(SEEN.captions[:8]).T
    with open(OUT / f"matrix_{name}.csv", "w", encoding="utf8") as f:
        f.write("row,col,cosine\n")
        for i in range(8):
            for j in range(8):
                f.write(f"{i},{j},{sim[i, j]:.3f}\n")
