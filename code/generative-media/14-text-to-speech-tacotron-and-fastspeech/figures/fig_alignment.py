"""Images: the attention weights on one validation sentence at steps 50, 250 and 1,000 of
training, without and with the guided-attention penalty (decoder steps down, tokens across)."""
from pathlib import Path

import numpy as np
from lab import tts
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
for name in ("unguided", "attention"):
    snapshots = tts.tts(name)[1]["snapshots"]
    for step in (50, 250, 1000):
        w = np.asarray(snapshots[step]).T  # tokens down, decoder steps across
        w = w / w.max(axis=0, keepdims=True)
        rgb = (colormaps["Blues"](w[::-1])[..., :3] * 255).astype(np.uint8)
        Image.fromarray(rgb).resize((w.shape[1] * 6, w.shape[0] * 6), Image.NEAREST).save(
            OUT / f"align_{name}_{step}.png", optimize=True)
    print(name, np.asarray(snapshots[1000]).shape)
