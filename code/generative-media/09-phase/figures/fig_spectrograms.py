"""Images: spectrograms in dB of the utterance, of its random-phase version and of Griffin-Lim
after 100 iterations, with the same colour scale (as in s04 and s07)."""
from pathlib import Path

import numpy as np
from lab import audio, speech
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
rng = np.random.default_rng(0)
random = audio.istft(magnitude * np.exp(2j * np.pi * rng.random(magnitude.shape)), length=len(x))
gl = audio.griffin_lim(magnitude, n_iter=100, seed=0, length=len(x))
top = 20 * np.log10(magnitude.max())
for name, signal in (("true", x), ("random", random), ("griffinlim", gl)):
    db = 20 * np.log10(np.abs(audio.stft(signal)) + 1e-9)
    scaled = np.clip((db - (top - 80)) / 80, 0, 1)[::-1]
    rgb = (colormaps["viridis"](scaled)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).resize((rgb.shape[1] * 3, 257), Image.NEAREST).save(OUT / f"spec_{name}.png",
                                                                              optimize=True)
# For the caption: each rebuild's magnitudes against the original's, in dB, over the cells within
# 60 dB of the peak, and at the harmonic peaks and valleys of /a/ below 1 kHz (frames 23 to 33).
true_db = 20 * np.log10(magnitude + 1e-9)
loud = true_db > top - 60
vowel = true_db[3:33, 23:34]
peaks, valleys = vowel > np.percentile(vowel, 80), vowel < np.percentile(vowel, 20)
with open(OUT / "differences.csv", "w", encoding="utf8") as f:
    f.write("signal,median,median_abs,p90_abs,a_peaks,a_valleys\n")
    for name, signal in (("random", random), ("griffinlim", gl)):
        d = 20 * np.log10(np.abs(audio.stft(signal)) + 1e-9) - true_db
        a = d[3:33, 23:34]
        f.write(f"{name},{np.median(d[loud]):.1f},{np.median(np.abs(d[loud])):.1f},"
                f"{np.percentile(np.abs(d[loud]), 90):.1f},{np.median(a[peaks]):.1f},"
                f"{np.median(a[valleys]):.1f}\n")
