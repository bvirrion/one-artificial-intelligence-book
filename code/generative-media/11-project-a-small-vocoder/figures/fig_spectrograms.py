"""Images: spectrograms in dB of a held-out S7 sentence and of a whisper, each next to the
vocoder's output from its log-mel frames, on one colour scale per pair."""
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import audio, vocoder  # noqa: E402
from s02_data import accept_set  # noqa: E402
from s04_run import load  # noqa: E402
from s08_ood import inputs  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model, _ = load()
pairs = {"s7": accept_set()[1][0].wave, "whisper": inputs()["whisper (S1)"]}
for name, wave in pairs.items():
    x = np.asarray(wave, dtype=np.float64)[:int(1.4 * audio.SR)]
    top = 20 * np.log10(np.abs(audio.stft(x)).max())
    for kind, signal in (("in", x), ("out", vocoder.synthesize(model, x))):
        db = 20 * np.log10(np.abs(audio.stft(signal)) + 1e-9)
        scaled = np.clip((db - (top - 80)) / 80, 0, 1)[::-1]
        rgb = (colormaps["viridis"](scaled)[..., :3] * 255).astype(np.uint8)
        Image.fromarray(rgb).resize((rgb.shape[1] * 3, 257), Image.NEAREST).save(
            OUT / f"spec_{name}_{kind}.png", optimize=True)
    print(name, f"{len(x) / audio.SR:.2f} s")
