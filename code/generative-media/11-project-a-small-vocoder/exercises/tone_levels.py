"""Exercise 8: steady tones at 200 Hz and 1 kHz, at -40, -20 and -6 dBFS, through the vocoder:
the level out, and how much of the output's energy lies within 50 Hz of the tone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
from lab import audio, vocoder  # noqa: E402
from s04_run import load  # noqa: E402

model, _ = load()
t = np.arange(audio.SR) / audio.SR
print("tone       level in   level out   energy within 50 Hz of the tone")
for f in (200, 1000):
    for db in (-40, -20, -6):
        x = 10 ** (db / 20) * np.sqrt(2) * np.sin(2 * np.pi * f * t)
        y = vocoder.synthesize(model, x)
        power = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        freqs = np.fft.rfftfreq(len(y), 1 / audio.SR)
        near = power[np.abs(freqs - f) <= 50].sum() / power.sum()
        print(f"{f:5d} Hz   {audio.rms_dbfs(x):8.1f}   {audio.rms_dbfs(y):9.1f}   {100 * near:30.1f}%")
