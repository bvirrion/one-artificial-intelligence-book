"""Book 12's image denoiser on single frames: every frame is fine, the clip is not."""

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

print(f"one filled square: data {videogen.square_frames(DATA).float().mean():.0%}, "
      f"samples {videogen.square_frames(video).float().mean():.0%}")
for name, clip in (("data", DATA[0:1]), ("sample", video[0:1])):
    xy = videogen.centres(clip)[0]
    print(f"{name:>6}: " + " ".join(f"({x:4.1f},{y:4.1f})" for x, y in xy.tolist()))
