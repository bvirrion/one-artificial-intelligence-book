"""A group of pictures: one intra-coded frame, then predicted frames; bytes against raw."""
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
q = np.round(video * 255).astype(np.int16)  # 8-bit values, as a codec sees them
G = 8  # one intra-coded frame every G frames


def encode(q):
    """Per frame: ("I", frame) or ("P", vectors, residual); the residual is kept exactly."""
    stream, decoded = [], None
    for t, frame in enumerate(q):
        if t % G == 0:
            stream.append(("I", frame))
            decoded = frame
        else:
            field = block_match(decoded, frame)
            residual = frame - compensate(decoded, field)
            stream.append(("P", field, residual))
            decoded = compensate(decoded, field) + residual
    return stream


def size(packet):
    """Bytes: 1 per value of an I frame; 2 per vector, 3 per non-zero residual value."""
    if packet[0] == "I":
        return packet[1].size
    return packet[1].size + 3 * int(np.count_nonzero(packet[2]))


def decode(stream):
    frames = []
    for packet in stream:
        if packet[0] == "I":
            frames.append(packet[1])
        else:
            frames.append(compensate(frames[-1], packet[1]) + packet[2])
    return np.stack(frames)


stream = encode(q)
print("decoded == clip:", np.array_equal(decode(stream), q))
print("bytes of frames 0 to 9:", " ".join(str(size(p)) for p in stream[:10]))
total = sum(size(p) for p in stream)
print(f"clip: {q.size} bytes raw, {total} coded, {q.size / total:.1f}x smaller")
