"""Which frequencies carry the decision: the GAN test clips with one band of the spectrum
removed at a time, real and fake alike, and the detector's AUC on what is left."""
import numpy as np
from detect import auc, detector
from lab import audio

BANDS = ((0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000))


def without(lo, hi):
    def change(w):
        spec = np.fft.rfft(w)
        f = np.fft.rfftfreq(len(w), 1 / audio.SR)
        spec[(f >= lo) & (f < hi)] = 0
        return np.fft.irfft(spec, len(w))
    return change


if __name__ == "__main__":
    model, _ = detector("gan")
    print(f"all bands            AUC {auc(model, 'gan'):.3f}")
    for lo, hi in BANDS:
        print(f"without {lo:4d}-{hi:4d} Hz  AUC {auc(model, 'gan', without(lo, hi)):.3f}")
