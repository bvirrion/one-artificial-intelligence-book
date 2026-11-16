"""Exercise 5: Griffin-Lim, 100 iterations, with the 400-sample Hann window at several hops:
the more the frames overlap, the more the magnitudes constrain the signal."""
import numpy as np
from lab import audio, speech

wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
print("  hop   overlap   magnitudes per sample   spectral convergence   SNR against x")
for hop in (50, 100, 160, 200, 300):
    magnitude = np.abs(audio.stft(x, hop=hop))
    y = audio.griffin_lim(magnitude, n_iter=100, seed=0, length=len(x), hop=hop)
    sc = audio.spectral_convergence(magnitude, np.abs(audio.stft(y, hop=hop)))
    print(f"{hop:5d}   {100 * (1 - hop / audio.WIN):6.1f}%   {magnitude.size / len(x):21.2f}"
          f"   {sc:20.4f}   {audio.snr_db(x, y):10.2f} dB")
