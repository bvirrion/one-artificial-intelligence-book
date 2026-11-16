"""Prediction from predictions only: with no residual, no intra frame, error grows."""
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


def compensate(prev, field):
    """The next frame predicted: each block copied from prev, displaced by its vector."""
    pad = np.pad(prev, ((0, 0), (R, R), (R, R)))
    out = np.empty_like(prev)
    for by, bx in np.ndindex(field.shape[:2]):
        (dx, dy), y, x = field[by, bx], R + by * B, R + bx * B
        out[:, y - R:y - R + B, x - R:x - R + B] = pad[:, y - dy:y - dy + B,
                                                       x - dx:x - dx + B]
    return out


clip = make_clip(2, frames=32, size=32, objects=2, speed=(0.6, 0.6), shapes=("disc",),
                 radius=(5.0, 6.0))
video = clip.video
closed, open_loop, guess = [], [], video[0]
for t in range(1, len(video)):
    field = block_match(video[t - 1], video[t])  # vectors always from the true frames
    closed.append(np.abs(video[t] - compensate(video[t - 1], field)).mean() * 255)
    guess = compensate(guess, field)  # moves the last prediction, never the true frame
    open_loop.append(np.abs(video[t] - guess).mean() * 255)
print("mean |error| per value, 8-bit levels, every 5th frame from frame 1:")
print("  from the true frame before:", " ".join(f"{e:5.2f}" for e in closed[::5]))
print("  from the last prediction:  ", " ".join(f"{e:5.2f}" for e in open_loop[::5]))
