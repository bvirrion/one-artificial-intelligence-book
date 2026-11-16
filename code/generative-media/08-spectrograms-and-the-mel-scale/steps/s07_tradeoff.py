"""Two clicks 5 ms apart and two tones 20 Hz apart: which window separates which pair."""
import numpy as np
from lab import audio
from scipy.signal import find_peaks

sr = 16000
clicks = np.zeros(sr)
clicks[[8000, 8080]] = 1.0  # 80 samples = 5 ms apart
t = np.arange(sr) / sr
tones = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 1020 * t)


def separated(db):
    """Two peaks within 6 dB of the top, each standing at least 3 dB above the dip between."""
    peaks, _ = find_peaks(db, prominence=3, height=db.max() - 6)
    return "yes" if len(peaks) >= 2 else "no"


print("window        bins     clicks 5 ms apart   tones 20 Hz apart")
for win in (64, 128, 256, 400, 800, 1600, 3200):
    n_fft = max(512, 2 ** int(np.ceil(np.log2(win))))
    energy = (np.abs(audio.stft(clicks, n_fft, win, hop=8)) ** 2).sum(axis=0)  # one a frame
    spectrum = np.abs(audio.stft(tones, n_fft, win, hop=400))[:, 5:-5].mean(axis=1)
    band = slice(round(900 * n_fft / sr), round(1120 * n_fft / sr))
    print(f"{win:5d} ({1000 * win / sr:5.1f} ms) {sr / n_fft:5.1f} Hz"
          f"   {separated(10 * np.log10(energy + 1e-20)):>12}"
          f"   {separated(20 * np.log10(spectrum[band])):>16}")
