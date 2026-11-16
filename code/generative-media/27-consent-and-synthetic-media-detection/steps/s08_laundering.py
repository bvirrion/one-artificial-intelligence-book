"""What an innocent upload does to the cues: the GAN test clips, real and fake alike, after a
gain change, noise, resampling to 8 kHz, a speech codec round trip, and a low-pass at 4 kHz."""
import numpy as np
from detect import auc, detector, generators
from lab import audio

if __name__ == "__main__":
    model, _ = detector("gan")
    rng = np.random.default_rng(0)
    codec_trip = generators()["codec"]

    def noise(w):
        return w + rng.normal(0.0, np.sqrt(np.mean(w**2)) * 10 ** (-20 / 20), len(w))

    def low_pass(w):
        spec = np.fft.rfft(w)
        spec[np.fft.rfftfreq(len(w), 1 / audio.SR) > 4000] = 0
        return np.fft.irfft(spec, len(w))

    changes = {"none": None, "gain x 0.5": lambda w: 0.5 * w, "noise at 20 dB SNR": noise,
               "resampled to 8 kHz": lambda w: audio.resample(audio.resample(w, 16000, 8000),
                                                              8000, 16000)[: len(w)],
               "low-pass at 4 kHz": low_pass, "codec round trip": codec_trip}
    for name, change in changes.items():
        print(f"{name:<20} AUC {auc(model, 'gan', change):.3f}")
