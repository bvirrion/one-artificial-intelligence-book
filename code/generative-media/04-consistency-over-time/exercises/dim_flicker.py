"""Exercise 1: the flicker that dimming every other frame by 20 % gives each of the five colours."""
from lab import clips

for name, rgb in clips.COLOURS.items():
    c = [2 * v - 1 for v in rgb]  # in [-1, 1]
    print(f"{name:>6}: flicker {sum(0.2 * (v + 1) for v in c) / 3:.3f}")
