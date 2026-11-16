"""Chart data: how deep the dip between two clicks 5 ms apart, and between two tones 20 Hz
apart, is for windows of 2 to 400 ms: 0 where one peak shows, capped at 40 dB (as in s07)."""
from pathlib import Path

import numpy as np
from lab import audio
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
sr = 16000
clicks = np.zeros(sr)
clicks[[8000, 8080]] = 1.0
t = np.arange(sr) / sr
tones = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 1020 * t)


def dip(db):
    """dB from the lower of the two highest peaks down to the lowest point between them."""
    peaks, _ = find_peaks(db, height=db.max() - 6)
    if len(peaks) < 2:
        return 0.0
    a, b = sorted(peaks[np.argsort(db[peaks])[::-1][:2]])
    return float(min(40.0, min(db[a], db[b]) - db[a:b + 1].min()))


with open(OUT / "resolution.csv", "w", encoding="utf8") as f:
    f.write("ms,clicks,tones\n")
    for win in np.unique(np.round(np.geomspace(32, 6400, 31)).tolist() + [128, 1600]).astype(int):
        n_fft = max(512, 2 ** int(np.ceil(np.log2(win))))
        energy = (np.abs(audio.stft(clicks, n_fft, win, hop=8)) ** 2).sum(axis=0)
        spectrum = np.abs(audio.stft(tones, n_fft, win, hop=400))[:, 5:-5].mean(axis=1)
        band = slice(round(900 * n_fft / sr), round(1120 * n_fft / sr))
        f.write(f"{1000 * win / sr:.2f},{dip(10 * np.log10(energy + 1e-20)):.2f},"
                f"{dip(20 * np.log10(spectrum[band])):.2f}\n")
