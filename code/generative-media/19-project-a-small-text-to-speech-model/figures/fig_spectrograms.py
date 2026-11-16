"""Images: spectrograms in dB of S3 saying a held-out sentence, of that recording's own log-mel
through the vocoder, and of the pipeline saying the same text in S3's voice, on one colour
scale."""
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import audio, speech  # noqa: E402
from s04_run import load  # noqa: E402
from s05_join import VOC, speak  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
u = speech.utterance(19_100, "S3", (4, 4))
made = speak(load()[0], u.text, "S3")
with torch.no_grad():
    mel = torch.tensor(audio.log_mel(u.wave), dtype=torch.float32)[None]
    revoiced = VOC(mel)[0, 0].numpy()
top = 20 * np.log10(np.abs(audio.stft(u.wave)).max())
for kind, signal in (("original", u.wave), ("vocoded", revoiced), ("synthesised", made)):
    db = 20 * np.log10(np.abs(audio.stft(np.asarray(signal, dtype=np.float64))) + 1e-9)
    scaled = np.clip((db - (top - 80)) / 80, 0, 1)[::-1]
    rgb = (colormaps["viridis"](scaled)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).resize((rgb.shape[1] * 3, 257), Image.NEAREST).save(
        OUT / f"spec_{kind}.png", optimize=True)
    print(kind, f"{len(signal) / audio.SR:.2f} s", u.text)
