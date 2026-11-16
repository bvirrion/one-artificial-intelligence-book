"""Images: spectrograms in dB of the chapter's utterance and of three vocoders' output from its
log-mel frames, on one colour scale (as in s05, s07 and s09)."""
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import audio, speech, vocoder  # noqa: E402
from s03_mulaw import mulaw_decode  # noqa: E402
from s04_tiny_wavenet import load  # noqa: E402
from s05_ar_cost import generate  # noqa: E402
from s09_discriminator import load_gan  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
signals = {"target": x,
           "wavenet": mulaw_decode(generate(load()[0], vocoder.features(x), len(x))[0]),
           "stft": vocoder.synthesize(vocoder.vocoder("stft")[0], x),
           "gan": vocoder.synthesize(load_gan(), x)}
top = 20 * np.log10(np.abs(audio.stft(x)).max())
for name, signal in signals.items():
    db = 20 * np.log10(np.abs(audio.stft(signal)) + 1e-9)
    scaled = np.clip((db - (top - 80)) / 80, 0, 1)[::-1]
    rgb = (colormaps["viridis"](scaled)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).resize((rgb.shape[1] * 3, 257), Image.NEAREST).save(
        OUT / f"spec_{name}.png", optimize=True)
