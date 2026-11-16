"""+12 dB of gain on speech: the samples beyond full scale are cut off, and new
high frequencies appear."""
import numpy as np
from lab import audio, speech

u = speech.utterance(4, speaker="S1")
x = u.wave.astype(np.float64)


def high_share(s, sr=16000, above=4000):
    """The share of the signal's energy above `above` Hz, in dB."""
    power = np.abs(np.fft.rfft(s)) ** 2
    return 10 * np.log10(power[round(above * len(s) / sr):].sum() / power.sum())


for gain_db in (0, 6, 12, 18):
    y = x * 10 ** (gain_db / 20)
    info = audio.write_wav(audio.sound_path("07-sound-as-data", f"speech_{gain_db}db.wav"), y)
    clipped = np.clip(y, -1, 1)
    print(f"+{gain_db:2d} dB: peak {audio.peak_dbfs(y):6.2f} dBFS, {info['clipped']:5d} "
          f"samples clipped ({info['clipped'] / len(y):.2%}), energy above 4 kHz "
          f"{high_share(clipped):6.1f} dB")
