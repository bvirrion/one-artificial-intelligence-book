"""Exercise 7: open-loop prediction with half-pixel vectors, against whole-pixel vectors."""
import numpy as np
from _steps import load

m = load("s08_drift")
video, B, R = m.video, m.B, m.R
HALVES = sorted(((dx / 2, dy / 2) for dx in range(-2 * R, 2 * R + 1) for dy in range(-2 * R, 2 * R + 1)),
                key=lambda s: abs(s[0]) + abs(s[1]))


def shifted(pad, y, x, dx, dy):
    """The block at (y, x) of the padded frame moved back by (dx, dy), averaging whole-pixel copies."""
    xs = sorted({int(np.floor(dx)), int(np.ceil(dx))})
    ys = sorted({int(np.floor(dy)), int(np.ceil(dy))})
    copies = [pad[:, y - j:y - j + B, x - i:x - i + B] for i in xs for j in ys]
    return sum(copies) / len(copies)


def match_half(prev, cur):
    _, H, W = cur.shape
    pad = np.pad(prev, ((0, 0), (R + 1, R + 1), (R + 1, R + 1)))
    field = np.zeros((H // B, W // B, 2))
    for by, bx in np.ndindex(H // B, W // B):
        y, x = R + 1 + by * B, R + 1 + bx * B
        block = cur[:, y - R - 1:y - R - 1 + B, x - R - 1:x - R - 1 + B]
        costs = [np.abs(block - shifted(pad, y, x, dx, dy)).sum() for dx, dy in HALVES]
        field[by, bx] = HALVES[int(np.argmin(costs))]
    return field


def compensate_half(prev, field):
    pad = np.pad(prev, ((0, 0), (R + 1, R + 1), (R + 1, R + 1)))
    out = np.empty_like(prev)
    for by, bx in np.ndindex(field.shape[:2]):
        y, x = R + 1 + by * B, R + 1 + bx * B
        out[:, y - R - 1:y - R - 1 + B, x - R - 1:x - R - 1 + B] = shifted(pad, y, x, *field[by, bx])
    return out


guess, errors, moving, halves = video[0], [], 0, 0
for t in range(1, len(video)):
    field = match_half(video[t - 1], video[t])
    moved = np.any(field != 0, axis=-1)
    moving, halves = moving + moved.sum(), halves + np.any(field[moved] % 1 != 0, axis=-1).sum()
    guess = compensate_half(guess, field)
    errors.append(np.abs(video[t] - guess).mean() * 255)
print(f"non-zero vectors: {moving}, of which with a half pixel: {halves}")
print("open loop, half-pixel vectors, frames 1, 16, 31:", " ".join(f"{errors[i]:.2f}" for i in (0, 15, 30)))
print("open loop, whole-pixel vectors, frames 1, 16, 31:",
      " ".join(f"{m.open_loop[i]:.2f}" for i in (0, 15, 30)))
