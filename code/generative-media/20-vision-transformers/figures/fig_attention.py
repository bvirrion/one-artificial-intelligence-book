"""Heatmap data: the class token's attention over the 8 x 8 patches in the last block, per head,
for the first two one-object test scenes (s09); and the scenes' own 8 x 8 object masks. One
file per scene and panel."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import runs  # noqa: E402
from lab.denoisers import patchify  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model = runs.load("vit", 20_000)[0]
images, labels = runs.TEST
x = images[labels[:, runs.KINDS.index("colour")] >= 0][:2]
with torch.no_grad():
    model(x)
maps = model.vit.attention_maps()[-1][:, :, 0, 1:]
on = (patchify(x, 4).std(-1) > 0.01).float()
for s in range(2):
    panels = {"object": on[s]} | {f"head{h}": maps[s, h] / maps[s, h].max()
                                  for h in range(maps.shape[1])}
    for name, grid in panels.items():
        with open(OUT / f"attention_{s}_{name}.csv", "w", encoding="utf8") as f:
            f.write("row,col,value\n")
            for p in range(64):
                f.write(f"{p // 8},{p % 8},{grid[p]:.3f}\n")
