"""The clip test: one constant velocity fitted to the square's centres, on data and samples."""
import torch
from lab import videogen
from lab.stepruns import trained


def train(name):
    image = trained(__file__, "frames")["state"] if name in videogen.INFLATED else None
    return videogen.train_video(name, image)


# The training runs: 4 to 8 min a model on one thread, once, then from the cache.
DATA, _ = videogen.moving_squares(64, seed=1)  # held-out clips, (64, 8, 3, 16, 16) in [-1, 1]
model = videogen.build("frames")
model.load_state_dict(trained(__file__, "frames")["state"])
video = videogen.sample(model, 64, seed=1)  # each of the 8 frames of a clip sampled alone


def report(name, clips):
    err = videogen.track_error(clips)
    q = err.nan_to_num(float("inf")).quantile(torch.tensor([0.25, 0.5, 0.75]))
    print(f"{name:>15}: track error quartiles {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f} px, "
          f"{err.isnan().float().mean():4.0%} with an empty frame")


report("data", DATA)
report("shuffled frames", DATA[:, torch.randperm(8, generator=torch.manual_seed(0))])
report("frame model", video)
