"""Griffin-Lim: alternate between the magnitudes we want and spectrograms a signal can have."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
history = []
y = audio.griffin_lim(magnitude, n_iter=100, seed=0, length=len(x),
                      log=lambda i, sc: history.append(sc))
for i in (0, 1, 4, 9, 24, 49, 99):
    print(f"iteration {i + 1:3d}: spectral convergence {history[i]:.4f}")
final = audio.spectral_convergence(magnitude, np.abs(audio.stft(y)))
print(f"after 100: {final:.4f}; never rises: {bool(np.all(np.diff(history) <= 1e-12))}")
