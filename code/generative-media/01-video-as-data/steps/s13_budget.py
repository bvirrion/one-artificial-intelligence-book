"""Tokens per clip: one token per patch, at three patchings, against the context of BASE."""
from lab.base_model import BASE


def tokens(frames, height, width, t, p):
    """Patches of t frames by p x p pixels: one token each."""
    return (frames // t) * (height // p) * (width // p)


print(f"context of BASE: {BASE.block_size} tokens")
print("our clip, 32 frames of 32x32:")
for t, p in ((1, 4), (2, 4), (4, 8)):
    print(f"  patches of {t} frame(s) x {p}x{p} pixels: {tokens(32, 32, 32, t, p):5d} tokens")
print("ten seconds at 24 frames a second, 256x256:")
for t, p in ((1, 16), (4, 16), (4, 64)):
    print(f"  patches of {t} frame(s) x {p}x{p} pixels: {tokens(240, 256, 256, t, p):6d}")
n = tokens(240, 256, 256, 1, 16)
ratio = (n / BASE.block_size) ** 2
print(f"attention over {n} tokens: {n * n:.2e} pairs, {ratio:.0f}x those of BASE")
