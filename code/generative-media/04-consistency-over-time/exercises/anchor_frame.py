"""Exercise 8: extension whose context always holds frame 0, the anchor, and the last 3 frames."""
import torch
from lab import longvideo, videogen
from lab.stepruns import trained


def train(name):
    if name == "frames":
        return videogen.train_video("frames")
    return longvideo.train_kind(name)


# The training runs: shared with the steps through the cache.
DATA, _, _ = longvideo.bouncing_squares(64, seed=1, frames=64)
model = longvideo.build("extend")
model.load_state_dict(trained(__file__, "extend")["state"])
model.eval()


def anchored(start, total):
    clip = start
    i = 0
    while clip.shape[1] < total:
        frames = torch.zeros(len(clip), longvideo.WINDOW, *clip.shape[2:])
        frames[:, 0], frames[:, 1:4] = clip[:, 0], clip[:, -3:]
        known = (torch.arange(longvideo.WINDOW) < 4)[None].expand(len(clip), -1)
        clip = torch.cat([clip, longvideo.complete(model, frames, known, i)[:, 4:]], dim=1)
        i += 1
    return clip[:, :total]


for name, clip in (("last 4", longvideo.extend(model, DATA[:32, :8], 64)),
                   ("anchor + last 3", anchored(DATA[:32, :8], 64))):
    print(f"{name:>15}: frames 56-63: {videogen.square_frames(clip[:, 56:]).float().mean():.0%} "
          f"square, colour drift {longvideo.drift(clip)[:, 56:].nanmean():.2f}, "
          f"speed {longvideo.speed(clip[:, 8:]).nanmean():.2f} px a frame")
