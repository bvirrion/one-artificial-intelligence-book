"""Exercise 6: the detector's margin from 3 to 20 dB: noise-only clips passed, and speech clips
passed, clean, at -40 dBFS, and with white noise at 10 and 0 dB SNR."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
from lab import asr, audio  # noqa: E402
from s04_greedy_ar import TEST  # noqa: E402
from s08_silence import noise_clips  # noqa: E402
from s09_vad import has_speech  # noqa: E402

rng = np.random.default_rng(1)
waves = [u.wave for u in TEST[:50]]
sets = {"noise only": noise_clips(),
        "speech": waves,
        "speech, -40 dBFS": [w * 10 ** ((-40 - audio.rms_dbfs(w)) / 20) for w in waves],
        "speech, SNR 10 dB": [asr.add_noise(w, 10, rng) for w in waves],
        "speech, SNR 0 dB": [asr.add_noise(w, 0, rng) for w in waves]}
print("margin " + "".join(f"{name:>19}" for name in sets))
for margin in (3, 6, 10, 15, 20):
    cells = [np.mean([has_speech(c, margin_db=margin) for c in clips]) for clips in sets.values()]
    print(f"{margin:4d} dB" + "".join(f"{100 * c:18.0f}%" for c in cells))
