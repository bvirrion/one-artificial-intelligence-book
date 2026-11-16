"""Exercise 8: the SNR of a signal against itself shifted by d samples (circularly),
measured and predicted from its power spectrum, and the spectral convergence of the shifted
magnitudes."""
import numpy as np
from lab import audio, speech

wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
power = np.abs(np.fft.rfft(x)) ** 2
power[1:-1] *= 2  # one-sided spectrum: every bin but DC and Nyquist stands for two
freqs = np.fft.rfftfreq(len(x), 1 / audio.SR)
magnitude = np.abs(audio.stft(x))
print("   d   measured SNR   predicted SNR   spectral convergence")
for d in (1, 2, 4, 8, 16, 80, 160):
    y = np.roll(x, d)
    ratio = (power * (2 - 2 * np.cos(2 * np.pi * freqs * d / audio.SR))).sum() / power.sum()
    mag = np.abs(audio.stft(y))
    if d % audio.HOP == 0:
        mag = np.roll(mag, -d // audio.HOP, axis=1)
    sc = audio.spectral_convergence(magnitude[:, 1:-1], mag[:, 1:-1])
    print(f"{d:4d}   {audio.snr_db(x, y):9.2f} dB   {-10 * np.log10(ratio):10.2f} dB"
          f"   {sc:20.4f}")
mean_f = (power * freqs).sum() / power.sum()
print(f"power-weighted mean frequency: {mean_f:.0f} Hz")
error = power * (2 - 2 * np.cos(2 * np.pi * freqs / audio.SR))  # of a 1-sample shift
high = freqs > 3000
print(f"above 3 kHz: {100 * power[high].sum() / power.sum():.1f}% of the power, "
      f"{100 * error[high].sum() / error.sum():.1f}% of the error of a 1-sample shift")
