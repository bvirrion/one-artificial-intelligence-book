"""Inflation: a video model that is the image model at step 0 if its new blocks are zero."""
import torch
from lab import videogen
from lab.stepruns import trained


def train(name):
    image = trained(__file__, "frames")["state"] if name in videogen.INFLATED else None
    return videogen.train_video(name, image)


# The training runs: 4 to 8 min a model on one thread, once, then from the cache.
DATA, _ = videogen.moving_squares(64, seed=1)  # held-out clips, (64, 8, 3, 16, 16) in [-1, 1]


def load(name):
    """A trained model of the chapter, from the cache."""
    image = trained(__file__, "frames")["state"] if name in videogen.INFLATED else None
    model = videogen.build(name, image)
    model.load_state_dict(trained(__file__, name)["state"])
    return model.eval()


def report(name, clips):
    err = videogen.track_error(clips)
    q = err.nan_to_num(float("inf")).quantile(torch.tensor([0.25, 0.5, 0.75]))
    print(f"{name:>15}: track error quartiles {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f} px; "
          f"{videogen.square_frames(clips).float().mean():4.0%} square frames")


image = load("frames")
torch.manual_seed(0)
x, t = torch.randn(4, 8, 3, 16, 16), torch.rand(4)
with torch.no_grad():
    alone = image(x.flatten(0, 1), t.repeat_interleave(8)).view(x.shape)
    for zero_init in (True, False):
        video_model = videogen.FactorisedDenoiser(image, zero_init=zero_init)
        diff = (video_model(x, t) - alone).abs().max()
        print(f"zero_init={zero_init!s:5}: max |video model - image model| = {diff:.2e}")
same = torch.equal(videogen.sample(videogen.FactorisedDenoiser(image), 8, seed=1),
                   videogen.sample(image, 8, seed=1))
print("zero-initialised video model samples the image model's clips exactly:", same)
