"""The same frame model, with one noise shared by all the frames of a clip."""
import torch
from lab import longvideo, videogen
from lab.flowmatch import ode_sample
from lab.stepruns import trained


def train(name):
    if name == "frames":
        return videogen.train_video("frames")
    return longvideo.train_kind(name)


# The training runs: 4 to 8 min a model on one thread, once, then from the cache.
DATA, _, _ = longvideo.bouncing_squares(64, seed=1, frames=64)  # held-out clips, 64 frames


def report(name, clips):
    print(f"{name:>15}: flicker {longvideo.flicker(clips).nanmean():.3f}, "
          f"speed {longvideo.speed(clips).nanmean():.2f} px a frame, "
          f"{videogen.square_frames(clips).float().mean():4.0%} square frames")


def load(name):
    model = videogen.build("frames") if name == "frames" else longvideo.build(name)
    model.load_state_dict(trained(__file__, name)["state"])
    return model.eval()


report("data", DATA[:, :8])
noise = torch.randn(64, 1, 3, 16, 16, generator=torch.Generator().manual_seed(1))
x_init = noise.expand(-1, 8, -1, -1, -1).reshape(512, 3, 16, 16)  # frame f of clip b: noise b
frames = ode_sample(load("frames"), x_init.shape, None, 20, x_init=x_init)
report("shared noise", frames.view(64, 8, 3, 16, 16).clamp(-1, 1))
