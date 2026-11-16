"""Image data: frames 6, 8, ..., 20 of an occluded clip behind a bar of width 6, of its extension
from its first 8 frames, and of its keyframes-first continuation (s07 and s09)."""
from pathlib import Path

from lab import longvideo, videogen
from lab.stepruns import trained


def train(name):
    if name == "frames":
        return videogen.train_video("frames")
    return longvideo.train_kind(name)


# The training runs: shared with the steps through the cache.
HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name


def load(name):
    model = longvideo.build(name)
    model.load_state_dict(trained(__file__, name)["state"])
    return model.eval()


CLIP = 3
clips, _, _ = longvideo.occluded(6)
start = clips[:, :8]
rows = [clips[CLIP], longvideo.extend(load("extend"), start, 40)[CLIP],
        longvideo.keyframes_first(load("keyframes"), load("infill"), start, 40)[CLIP]]
GAP, S = 2, 16
width, height = 8 * S + 7 * GAP, len(rows) * S + (len(rows) - 1) * GAP
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "occlusion.csv", "w", encoding="utf8") as f:
    f.write("x,y,r,g,b\n")
    for y in range(height):
        r, py = divmod(y, S + GAP)
        for x in range(width):
            frame, px = divmod(x, S + GAP)
            if py >= S or px >= S:
                rgb = (1.0, 1.0, 1.0)
            else:
                rgb = ((rows[r][6 + 2 * frame, :, py, px] + 1) / 2).clamp(0, 1).tolist()
            f.write(f"{x},{height - 1 - y}," + ",".join(f"{v:.3f}" for v in rgb) + "\n")
