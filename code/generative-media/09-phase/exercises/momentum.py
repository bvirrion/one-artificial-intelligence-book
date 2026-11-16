"""Exercise 6: fast Griffin-Lim for several momenta: spectral convergence after 25 and 100
iterations, and how many times it rose from one iteration to the next."""
import numpy as np
from lab import audio, speech

wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
print("momentum   after 25   after 100   rises")
for momentum in (0.0, 0.5, 0.9, 0.99, 1.0, 1.1, 1.5):
    history = []
    audio.griffin_lim(magnitude, n_iter=100, momentum=momentum, seed=0, length=len(x),
                      log=lambda i, sc, h=history: h.append(sc))
    rises = int((np.diff(history) > 1e-12).sum())
    print(f"{momentum:8.2f}   {history[24]:8.4f}   {history[99]:9.4f}   {rises:5d}")
