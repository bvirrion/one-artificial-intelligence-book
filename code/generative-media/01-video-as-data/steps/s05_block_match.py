"""Block matching: one motion vector for each 4x4 block, searched within +-3 pixels."""
import numpy as np
from lab.clips import make_clip

B, R = 4, 3  # block size and search range, in pixels
SHIFTS = sorted(((dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1)),
                key=lambda s: abs(s[0]) + abs(s[1]))  # on a tie, the smaller shift wins


def block_match(prev, cur):
    """(H/B, W/B, 2) vectors (dx, dy): block (by, bx) of cur is prev moved by (dx, dy)."""
    _, H, W = cur.shape
    pad = np.pad(prev, ((0, 0), (R, R), (R, R)))
    field = np.zeros((H // B, W // B, 2), dtype=int)
    for by, bx in np.ndindex(H // B, W // B):
        y, x = R + by * B, R + bx * B
        block = cur[:, y - R:y - R + B, x - R:x - R + B]
        costs = [np.abs(block - pad[:, y - dy:y - dy + B, x - dx:x - dx + B]).sum()
                 for dx, dy in SHIFTS]  # sum of absolute differences
        field[by, bx] = SHIFTS[int(np.argmin(costs))]
    return field


clip = make_clip(2, frames=32, size=32, objects=2, speed=(0.6, 0.6), shapes=("disc",),
                 radius=(5.0, 6.0))
video = clip.video
moves = clip.tracks[:, 1] - clip.tracks[:, 0]
print("true motion, frame 0 to 1:", "  ".join(f"({dx:+.2f}, {dy:+.2f})" for dx, dy in moves))
for t in (1, 2):
    field = block_match(video[t - 1], video[t])
    print(f"vectors (dx,dy) of frame {t}, blocks rows 1-5, '.' for (0,0):")
    for row in field[1:6]:
        cells = " ".join(f"{dx:+d},{dy:+d}" if dx or dy else "  .  " for dx, dy in row)
        print(("  " + cells).rstrip())
