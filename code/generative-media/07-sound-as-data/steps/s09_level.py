"""Levels in dBFS: decibels against a full-scale square wave of amplitude 1."""
import numpy as np
from lab import audio, speech

sr = 16000
t = np.arange(sr) / sr
rng = np.random.default_rng(0)
signals = {"full-scale sine": np.sin(2 * np.pi * 440 * t),
           "half-scale sine": 0.5 * np.sin(2 * np.pi * 440 * t),
           "uniform noise": rng.uniform(-1, 1, sr),
           "speech, S1": speech.utterance(4, speaker="S1").wave}
for name, x in signals.items():
    rms, peak = audio.rms_dbfs(x), audio.peak_dbfs(x)
    print(f"{name:>16}: RMS {rms:6.2f} dBFS, peak {peak:6.2f} dBFS, "
          f"crest factor {peak - rms:5.2f} dB")
print(f"by formula: sine {20 * np.log10(1 / np.sqrt(2)):.2f}, "
      f"noise {20 * np.log10(1 / np.sqrt(3)):.2f}")
