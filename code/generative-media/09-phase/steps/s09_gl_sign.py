"""Signals with the same magnitudes: the sign flipped, and the whole signal shifted in time."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
candidates = {"-x": -x, "x one hop later": np.roll(x, audio.HOP),
              "x 1 sample later": np.roll(x, 1), "x 8 samples later": np.roll(x, 8)}
print("signal               spectral convergence   SNR against x")
for name, y in candidates.items():
    mag = np.abs(audio.stft(y))
    if name == "x one hop later":
        mag = np.roll(mag, -1, axis=1)  # compare frame t + 1 with frame t
    sc = audio.spectral_convergence(magnitude[:, 1:-1], mag[:, 1:-1])
    print(f"{name:<20} {sc:20.4f}   {audio.snr_db(x, y):10.2f} dB")
