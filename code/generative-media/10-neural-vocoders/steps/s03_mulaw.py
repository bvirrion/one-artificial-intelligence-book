"""Mu-law companding to 256 levels against plain 8-bit quantisation, loud and quiet."""
import numpy as np
from lab import audio, speech

MU = 255


def mulaw_encode(x, mu=MU):
    """[-1, 1] -> integer classes 0..mu, fine steps near 0, coarse near +-1."""
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    return np.clip(np.round((y + 1) / 2 * mu), 0, mu).astype(np.int64)


def mulaw_decode(q, mu=MU):
    y = 2 * q / mu - 1
    return np.sign(y) * np.expm1(np.abs(y) * np.log1p(mu)) / mu


def linear8(x):
    """Plain 8-bit samples, as chapter 7 stored them: 256 even steps of 1/128."""
    return np.clip(np.round(x * 128), -128, 127) / 128


if __name__ == "__main__":
    wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
    x = wave.astype(np.float64)
    print("level        linear 8-bit SNR   mu-law 8-bit SNR")
    for db in (-20, -40, -60):
        s = x * 10 ** ((db + 20) / 20)  # the utterance is at -20 dBFS
        print(f"{audio.rms_dbfs(s):5.1f} dBFS   {audio.snr_db(s, linear8(s)):12.1f} dB"
              f"   {audio.snr_db(s, mulaw_decode(mulaw_encode(s))):13.1f} dB")
    steps = np.diff(mulaw_decode(np.arange(MU + 1)))
    print(f"mu-law step near 0: {steps[MU // 2]:.2e}; near 1: {steps[-1]:.2e};"
          f" linear: {1 / 128:.2e}")
