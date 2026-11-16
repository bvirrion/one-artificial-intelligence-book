"""Images: the spectrogram (dB) and the log-mel spectrogram of the chapter's utterance, as PNGs
with low frequencies at the bottom, and the phoneme boundaries as a CSV (as in s05 and s09)."""
from pathlib import Path

import numpy as np
from lab import audio, speech
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
phonemes = speech.read("sa mele lio pu")
wave, alignment = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)


def save(values, low, name, height):
    scaled = np.clip((values - low) / (values.max() - low), 0, 1)[::-1]  # top row = top band
    rgb = (colormaps["viridis"](scaled)[..., :3] * 255).astype(np.uint8)
    image = Image.fromarray(rgb).resize((rgb.shape[1] * 4, height), Image.NEAREST)
    image.save(OUT / name, optimize=True)


db = 20 * np.log10(np.abs(audio.stft(wave)) + 1e-9)
save(db, db.max() - 80, "spectrogram.png", 257 * 2)
logmel = audio.log_mel(wave)
save(logmel, logmel.max() - np.log(1e4), "logmel.png", 40 * 8)
with open(OUT / "phonemes.csv", "w", encoding="utf8") as f:
    f.write("phoneme,start,end,middle\n")
    for p, s, e in alignment:
        f.write(f"{p},{s:.4f},{e:.4f},{(s + e) / 2:.4f}\n")
