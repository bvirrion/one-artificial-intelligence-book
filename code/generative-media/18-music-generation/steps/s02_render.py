"""Notes to sound: six harmonics per note, a 10-ms attack and a decay, at 16 kHz. The tune of
s01 as a WAV file."""

import music
import numpy as np
from lab import audio

if __name__ == "__main__":
    notes = music.tune(0)[1]
    wave = music.render(notes)
    print(f"{len(notes)} notes, {music.BARS} bars of {music.BAR} eighths at"
          f" {music.EIGHTH * 1000:.0f} ms: {len(wave) / music.SR:.2f} s,"
          f" {len(wave):,} samples")
    print(f"peak {np.abs(wave).max():.2f}, RMS {np.sqrt(np.mean(wave**2)):.3f}")
    info = audio.write_wav(audio.sound_path("18-music-generation", "tune0.wav"), wave)
    print(f"wrote tune0.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
