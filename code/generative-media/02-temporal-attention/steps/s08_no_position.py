"""Drop the frame position: the frames come out as a set of positions, not a path."""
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



def reordered(clips):
    """The same clips with frames put in order along each clip's main axis of motion."""
    p = videogen.centres(clips).nan_to_num()  # (B, F, 2)
    d = p - p.mean(dim=1, keepdim=True)
    axis = torch.linalg.svd(d).Vh[:, 0]  # (B, 2)
    order = (d @ axis[..., None]).squeeze(-1).argsort(dim=1)
    return clips[torch.arange(len(clips))[:, None], order]


for name in ("inflated", "no_position"):
    clips = videogen.sample(load(name), 64, seed=1)
    report(name, clips)
    report("  reordered", reordered(clips))
