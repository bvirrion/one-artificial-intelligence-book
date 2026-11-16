"""One layout and caption, eight samples at control strengths 0, 0.5, 1 and 1.5, with the
layout map in the first column."""
import numpy as np
import torch
from _common import OUT
from lab.diffusion import ddpm_sample, guided
from lab.scenes import make_scenes
from PIL import Image
from s01_layout import layouts
from s02_text_model import captions_to_context
from s04_control_train import controlled
from s04_train import SCHEDULE

model, test = controlled(), make_scenes(64, seed=12)
pick = 1
model.layout = layouts(test)[pick:pick + 1].repeat(8, 1, 1, 1)
cond = captions_to_context([test.captions[pick]] * 8)
SCALE_PX, GAP, tile = 2, 4, 64
canvas = np.full((4 * (tile + GAP) - GAP, 9 * (tile + GAP) - GAP, 3), 255, np.uint8)
grey = (255 * (1 - 0.6 * model.layout[0, 0])).byte().numpy()
for r, strength in enumerate((0.0, 0.5, 1.0, 1.5)):
    model.strength = strength
    x = ddpm_sample(guided(model, 3.0), SCHEDULE, (8, 3, 32, 32),
                    torch.Generator().manual_seed(0), cond=cond, target="v")
    images = (255 * ((x + 1) / 2).clamp(0, 1)).round().byte().permute(0, 2, 3, 1).numpy()
    top = r * (tile + GAP)
    canvas[top:top + tile, :tile] = np.kron(grey, np.ones((2, 2), np.uint8))[..., None]
    for c, im in enumerate(images):
        left = (c + 1) * (tile + GAP)
        canvas[top:top + tile, left:left + tile] = np.kron(im, np.ones((2, 2, 1), np.uint8))
Image.fromarray(canvas).save(OUT / "strength.png")
print("caption:", test.captions[pick])
