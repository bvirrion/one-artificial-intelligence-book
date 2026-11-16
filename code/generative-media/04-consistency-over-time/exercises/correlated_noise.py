"""Exercise 4: the frame model with noise partly shared across a clip's frames."""
import torch
from lab import longvideo, videogen
from lab.stepruns import trained


def train(name):
    if name == "frames":
        return videogen.train_video("frames")
    return longvideo.train_kind(name)


# The training runs: shared with the steps through the cache.
from lab.flowmatch import ode_sample  # noqa: E402

model = videogen.build("frames")
model.load_state_dict(trained(__file__, "frames")["state"])
model.eval()
g = torch.Generator().manual_seed(1)
shared, own = torch.randn(64, 1, 3, 16, 16, generator=g), torch.randn(64, 8, 3, 16, 16, generator=g)
for rho in (0.0, 0.5, 0.9, 1.0):
    x = (rho ** 0.5 * shared + (1 - rho) ** 0.5 * own).reshape(512, 3, 16, 16)
    clip = ode_sample(model, x.shape, None, 20, x_init=x).view(64, 8, 3, 16, 16).clamp(-1, 1)
    print(f"rho {rho:.1f}: flicker {longvideo.flicker(clip).nanmean():.3f}, "
          f"speed {longvideo.speed(clip).nanmean():.2f} px a frame, "
          f"{videogen.square_frames(clip).float().mean():.0%} square frames")
