"""Fast Griffin-Lim: the same projections with momentum; iterations to reach a convergence."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
curves = {}
for momentum in (0.0, 0.99):
    history = []
    audio.griffin_lim(magnitude, n_iter=200, momentum=momentum, seed=0, length=len(x),
                      log=lambda i, sc, h=history: h.append(sc))
    curves[momentum] = np.array(history)
for target in (0.30, 0.20, 0.15, 0.10):
    reached = [int(np.argmax(c <= target)) + 1 if (c <= target).any() else None
               for c in curves.values()]
    print(f"spectral convergence {target:.2f}: plain after {reached[0]},"
          f" fast after {reached[1]}")
print(f"after 200: plain {curves[0.0][-1]:.4f}, fast {curves[0.99][-1]:.4f}")
