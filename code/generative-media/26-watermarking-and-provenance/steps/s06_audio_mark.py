"""A spread-spectrum mark in nine seconds of synthetic speech: its level, the detector on the
plain and marked clip and with 100 wrong keys, and after three things a file meets."""
import numpy as np
from lab import audio
from media import clip, detect_audio, mark_audio, transforms

if __name__ == "__main__":
    plain = clip()
    marked = mark_audio(plain)
    print(f"{len(plain) / audio.SR:.1f} s; the mark sits {audio.snr_db(plain, marked):.1f} dB"
          f" under the speech")
    print(f"plain z {detect_audio(plain):5.2f}   marked z {detect_audio(marked):5.2f}")
    wrong = [detect_audio(marked, key) for key in range(1000, 1100)]
    print(f"marked clip, 100 wrong keys: largest |z| {np.max(np.abs(wrong)):.2f}")
    for name, change in list(transforms().items())[:3]:
        print(f"{name:<20} z {detect_audio(change(marked)):5.2f}")
