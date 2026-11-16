"""The random-phase signal's own STFT is not the spectrogram it was made from."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
rng = np.random.default_rng(0)
given = magnitude * np.exp(2j * np.pi * rng.random(magnitude.shape))
y = audio.istft(given, length=len(x))
again = audio.stft(y)
print(f"spectral convergence of |STFT(y)| against the magnitudes given: "
      f"{audio.spectral_convergence(magnitude, np.abs(again)):.3f}")
own = audio.spectral_convergence(magnitude, np.abs(audio.stft(x)))
print(f"of the true signal's own STFT: {own:.3f}")
energy = np.sum(np.abs(again) ** 2) / np.sum(magnitude ** 2)
print(f"energy kept by the round trip: {energy:.3f} of the given spectrogram's")
redundancy = magnitude.size * 2 / len(x)
print(f"numbers in the STFT (real and imaginary) per sample of signal: {redundancy:.2f}")
