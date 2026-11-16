"""Chart data: the square's colour drift frame by frame over 64 frames, for 32 held-out clips
extended from their first 8 frames by three schemes (s05, s06, s09)."""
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


DATA, _, _ = longvideo.bouncing_squares(64, seed=1, frames=64)
start = DATA[:32, :8]
noisy = load("extend_noisy")
noisy.noise_level = 0.1
curves = {"data": DATA[:32], "extend": longvideo.extend(load("extend"), start, 64),
          "augmented": longvideo.extend(noisy, start, 64),
          "keyframes": longvideo.keyframes_first(load("keyframes"), load("infill"), start, 64)}
drift = {k: longvideo.drift(v).nanmean(dim=0) for k, v in curves.items()}
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "drift.csv", "w", encoding="utf8") as f:
    f.write("frame," + ",".join(drift) + "\n")
    for i in range(64):
        f.write(f"{i}," + ",".join(f"{d[i]:.4f}" for d in drift.values()) + "\n")
