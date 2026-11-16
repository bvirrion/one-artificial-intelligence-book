"""Exercise 8: the checkerboard measure of s09 on the DCGAN's fixed-z samples during training."""
import _path  # noqa: F401
from s08_dcgan import trained
from s09_checker import pattern

_, snaps, log = trained()
for (step, _, _), samples in zip(log, snaps, strict=True):
    print(f"step {step:4d}: pattern {pattern(samples):.3f}")
