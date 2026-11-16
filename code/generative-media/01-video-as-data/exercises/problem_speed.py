"""Weekend problem, Part IV: compression factor of one disc against its speed, for two search ranges."""
import numpy as np
from _steps import load
from lab.clips import make_clip

m = load("s07_gop")


def factor(speed, R):
    m.R = R
    m.SHIFTS = sorted(((dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1)),
                      key=lambda s: abs(s[0]) + abs(s[1]))
    clip = make_clip(3, frames=32, objects=1, speed=(speed, speed), shapes=("disc",),
                     radius=(5.5, 5.5), directions=("right",))
    q = np.round(clip.video * 255).astype(np.int16)
    sizes = [m.size(p) for p in m.encode(q)]
    p_frames = [b for b, p in zip(sizes, range(len(sizes)), strict=True) if p % m.G]
    return q.size / sum(sizes), np.mean(p_frames)


for R in (3, 6):
    print(f"R = {R}: {(2 * R + 1) ** 2} displacements per block")
    for speed in (0.5, 1, 2, 3, 4, 5, 6) if R == 3 else (4, 5, 6):
        f, p = factor(speed, R)
        print(f"  speed {speed}: {f:.2f}x, mean P-frame {p:.0f} bytes")
