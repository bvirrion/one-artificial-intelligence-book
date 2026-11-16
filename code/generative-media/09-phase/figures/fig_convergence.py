"""Chart data: spectral convergence against Griffin-Lim iterations, plain and with momentum 0.99,
on the chapter's utterance (as in s07 and s11)."""
from pathlib import Path

import numpy as np
from lab import audio, speech

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
curves = []
for momentum in (0.0, 0.99):
    history = []
    audio.griffin_lim(magnitude, n_iter=200, momentum=momentum, seed=0, length=len(x),
                      log=lambda i, sc, h=history: h.append(sc))
    curves.append(history)
with open(OUT / "convergence.csv", "w", encoding="utf8") as f:
    f.write("iteration,plain,fast\n")
    for i, (a, b) in enumerate(zip(*curves, strict=True)):
        f.write(f"{i + 1},{a:.5f},{b:.5f}\n")
