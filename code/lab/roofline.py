"""The roofline model, as Book 7 ch. 5 builds it: a machine reduced to two numbers, a peak rate of arithmetic and a
memory bandwidth, and a kernel reduced to two counts, its FLOPs and the bytes it moves to or from that memory.

    from lab.roofline import Roof, intensity, utilisation
    laptop = Roof(150e9, 20e9, "laptop core")       # FLOP/s and bytes/s, measured or published
    laptop.ridge()                                  # 7.5 FLOP per byte: below it a kernel waits on memory
    laptop.attainable(intensity(flops, nbytes))     # the roof's FLOP/s at that intensity
    laptop.predict(flops, nbytes)                   # seconds: max(flops / peak, bytes / bandwidth)
    laptop.limit(flops, nbytes)                     # "memory" or "compute"
    utilisation(model_flops, seconds, peak)         # model FLOP utilisation when the FLOPs are the model's

What is modelled. A kernel's time is the larger of two times, its arithmetic at the peak rate and its traffic at the
bandwidth, as if the two overlapped perfectly and nothing else cost anything. The intensity is FLOPs per byte of the
traffic the caller counts: the caller chooses which memory (DRAM, HBM, a cache) and whether the bytes are the
compulsory ones or every byte really moved, and the answer is only as good as that choice.

What is not. Latency, launch and dispatch overheads, the time to reach the peak, partial overlap, several memories at
once (make one Roof per level), several kinds of arithmetic at once (one Roof per peak: FP32, a matrix unit's ...).
Nothing here measures anything; the numbers come from the caller, and a chapter that uses them names their tier.
"""
from dataclasses import dataclass

import numpy as np


def _out(x):
    """A float for a scalar, an array otherwise."""
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x


def intensity(flops, nbytes):
    """Arithmetic intensity: FLOPs per byte moved. Zero bytes gives infinity (a kernel that never touches memory)."""
    f, b = np.asarray(flops, dtype=float), np.asarray(nbytes, dtype=float)
    if np.any(f < 0) or np.any(b < 0):
        raise ValueError("FLOPs and bytes must be non-negative")
    with np.errstate(divide="ignore", invalid="ignore"):
        return _out(np.where(b > 0, f / np.where(b > 0, b, 1), np.inf))


def utilisation(flops, seconds, peak_flops):
    """Share of a peak used: flops / seconds / peak_flops. With the model's FLOPs (forward and backward of the model
    as written, nothing recomputed) it is the model FLOP utilisation; with every FLOP the hardware executed,
    recomputation included, the hardware FLOP utilisation. The arithmetic is the same; the numerator differs."""
    if np.any(np.asarray(seconds) <= 0) or peak_flops <= 0:
        raise ValueError("seconds and peak_flops must be positive")
    return _out(np.asarray(flops, dtype=float) / np.asarray(seconds, dtype=float) / peak_flops)


@dataclass(frozen=True)
class Roof:
    """One machine, one memory, one kind of arithmetic. peak_flops in FLOP/s, bandwidth in bytes/s."""

    peak_flops: float
    bandwidth: float
    name: str = "roof"

    def __post_init__(self):
        if self.peak_flops <= 0 or self.bandwidth <= 0:
            raise ValueError("peak_flops and bandwidth must be positive")

    def ridge(self) -> float:
        """Machine balance: the intensity, in FLOPs per byte, at which the two limits meet."""
        return self.peak_flops / self.bandwidth

    def attainable(self, intensity_):
        """The roof at an intensity (scalar or array): min(peak, bandwidth * intensity), in FLOP/s."""
        i = np.asarray(intensity_, dtype=float)
        if np.any(i < 0):
            raise ValueError("intensity must be non-negative")
        return _out(np.minimum(self.peak_flops, self.bandwidth * i))

    def predict(self, flops, nbytes):
        """Predicted seconds: max(flops / peak, bytes / bandwidth). Scalars or arrays of the same shape."""
        f, b = np.asarray(flops, dtype=float), np.asarray(nbytes, dtype=float)
        if np.any(f < 0) or np.any(b < 0):
            raise ValueError("FLOPs and bytes must be non-negative")
        return _out(np.maximum(f / self.peak_flops, b / self.bandwidth))

    def limit(self, flops, nbytes) -> str:
        """"memory" if the traffic's time is the larger, else "compute" (a tie, at the ridge, counts as compute)."""
        return "memory" if float(nbytes) / self.bandwidth > float(flops) / self.peak_flops else "compute"

    def efficiency(self, flops, nbytes, seconds):
        """Share of the roof a measured run reached: predicted seconds / measured seconds (1 is on the roof, more than
        1 is above it, which means the counted bytes did not all come from this memory)."""
        s = np.asarray(seconds, dtype=float)
        if np.any(s <= 0):
            raise ValueError("seconds must be positive")
        return _out(np.asarray(self.predict(flops, nbytes)) / s)

    def __str__(self):
        return (f"{self.name}: {self.peak_flops / 1e9:,.1f} GFLOP/s, {self.bandwidth / 1e9:,.1f} GB/s, "
                f"ridge {self.ridge():,.2f} FLOP/byte")
