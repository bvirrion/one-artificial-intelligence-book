"""Plain overlap-add, no division: exact only if the shifted windows add up to a constant."""
import numpy as np
from lab import audio

win = audio.WIN
w = audio.hann(win, win)
for hop in (100, 160, 200, 300):
    total = np.zeros(win * 8)
    for start in range(0, len(total) - win + 1, hop):
        total[start:start + win] += w
    middle = total[win:-win]  # away from the ends
    ripple = 20 * np.log10(middle.max() / middle.min())
    print(f"hop {hop}: summed Hann windows between {middle.min():.3f} and {middle.max():.3f}, "
          f"ripple {ripple:.2f} dB at {audio.SR / hop:.0f} Hz")

t = np.arange(audio.SR) / audio.SR
x = 0.5 * np.sin(2 * np.pi * 440 * t)
for hop in (200, 160):
    frames = np.fft.irfft(audio.stft(x, win, win, hop).T, n=win, axis=1)  # windowed once
    out = np.zeros(win + hop * (len(frames) - 1))
    for k, frame in enumerate(frames):
        out[k * hop:k * hop + win] += frame
    out = out[win // 2:win // 2 + len(x)] / (w.sum() / hop)  # divided by the average gain only
    snr = audio.snr_db(x[win:-win], out[win:-win])
    print(f"hop {hop}, plain overlap-add: SNR {snr:5.1f} dB")
