"""A model trained with the first frame as condition, sampled with classifier-free guidance."""
import math

import torch
from lab import videogen
from lab.diffusion import guided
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



def velocity(clips):
    """Each clip's fitted velocity (vx, vy) in pixels per frame."""
    p = videogen.centres(clips).nan_to_num()
    f = torch.arange(clips.shape[1], dtype=torch.float32)
    f = (f - f.mean())[:, None]
    return ((p - p.mean(dim=1, keepdim=True)) * f).sum(dim=1) / (f ** 2).sum()


def directions(clips):
    """Distinct compass directions (of 8) among each group of 8 samples, on average."""
    v = velocity(clips)
    sector = (torch.atan2(v[:, 1], v[:, 0]) / (math.pi / 4)).round() % 8
    return sum(len(g.unique()) for g in sector.view(-1, 8)) / (len(clips) // 8)


def jump(clips, first):
    """Median distance in pixels from the given frame's square to frame 0's."""
    p, q = videogen.centres(clips)[:, 0], videogen.centres(first[:, None])[:, 0]
    return float((p - q).norm(dim=-1).nan_to_num(float("inf")).median())


model = load("first_frame")
first = DATA[:8, 0].repeat_interleave(8, dim=0)  # 8 first frames, 8 samples of each
for w in (0.0, 1.0, 3.0):
    clips = videogen.sample(guided(model, w), 64, seed=1, cond=first)
    report(f"guidance {w:.0f}", clips)
    print(f"{'':>15}  given square to frame 0: {jump(clips, first):.2f} px; "
          f"{directions(clips):.1f} directions of 8 per first frame")
