"""The same 440 Hz tone sampled at 800 Hz: which frequency do the samples fit?"""
import numpy as np

sr = 800
t = np.arange(sr) / sr
x = np.sin(2 * np.pi * 440 * t)


def misfit(f):
    """The mean squared error of the best sine plus cosine of frequency f, fitted to x."""
    basis = np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)], axis=1)
    coef, *_ = np.linalg.lstsq(basis, x, rcond=None)
    return float(np.mean((basis @ coef - x) ** 2))


grid = np.arange(1, 400)  # every whole frequency below half the sample rate
best = grid[np.argmin([misfit(f) for f in grid])]
print(f"best fit below {sr // 2} Hz: {best} Hz, error {misfit(best):.1e}")
print(f"440 Hz itself: error {misfit(440):.1e}; 300 Hz: error {misfit(300):.2f}")
