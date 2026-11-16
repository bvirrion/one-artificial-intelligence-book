"""Exercise 4: Griffin-Lim from different starting phases. Five random starts, zero phase,
and the true phase with noise of growing size; spectral convergence and SNR after 100
iterations."""
import numpy as np
from lab import audio, speech

wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
spec = audio.stft(x)
magnitude = np.abs(spec)


def gl(phase, n_iter=100):
    for _ in range(n_iter):
        rebuilt = audio.stft(audio.istft(magnitude * phase, length=len(x)))
        phase = np.exp(1j * np.angle(rebuilt))
    y = audio.istft(magnitude * phase, length=len(x))
    return audio.spectral_convergence(magnitude, np.abs(audio.stft(y))), audio.snr_db(x, y)


starts = {f"random, seed {s}": np.exp(2j * np.pi * np.random.default_rng(s).random(spec.shape))
          for s in range(5)}
starts["zero phase"] = np.ones(spec.shape)
true = np.angle(spec)
for sigma in (0.1, 0.5, 1.0, 2.0):
    noise = np.random.default_rng(9).normal(0, sigma, spec.shape)
    starts[f"true phase + noise {sigma}"] = np.exp(1j * (true + noise))
print("start                       spectral convergence   SNR against x")
for name, phase in starts.items():
    sc, snr = gl(phase)
    print(f"{name:<27} {sc:20.4f}   {snr:10.2f} dB")
