"""Images and chart data: the log-mel frames of one sentence, real and from each model, on one
colour scale; and the fine detail of each band (s10), averaged over the 30 sentences of s10."""
from pathlib import Path

import numpy as np
import torch
from lab import audio, tts
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
models = {name: tts.tts(name)[0] for name in ("attention", "duration", "variance")}
real = tts.corpus(30, seed=70, n_words=(4, 4))
torch.manual_seed(0)
mels = {"real": [audio.log_mel(u.wave) for u in real]}
for name, model in models.items():
    with torch.no_grad():
        outs = [model.synthesize(torch.tensor(tts.tokens(u.text)))[0] for u in real]
    mels[name] = [tts.denormalise(f) for f in outs]
lo, hi = np.log(audio.FLOOR), max(m[0].max() for m in mels.values())
for name, ms in mels.items():
    scaled = np.clip((ms[0] - lo) / (hi - lo), 0, 1)[::-1]
    rgb = (colormaps["viridis"](scaled)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).resize((rgb.shape[1] * 2, 160), Image.NEAREST).save(
        OUT / f"mel_{name}.png", optimize=True)
with open(OUT / "band_detail.csv", "w", encoding="utf8") as f:
    f.write("band," + ",".join(mels) + "\n")
    per = {
        name: np.mean([np.var(m[:, 1:-1] - 0.5 * (m[:, :-2] + m[:, 2:]), axis=1) for m in ms], 0)
        for name, ms in mels.items()
    }
    for b in range(40):
        f.write(f"{b + 1}," + ",".join(f"{per[name][b]:.3f}" for name in mels) + "\n")
print(real[0].text, {name: ms[0].shape[1] for name, ms in mels.items()})
