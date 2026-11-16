"""The first frame given: replace frame 0 at each step of the sampler (replacement)."""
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



def replace_first(model, first, seed, steps=20):
    """Euler sampling with frame 0 reset at each step to the given frame noised to t."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(first), 8, 3, 16, 16, generator=g)
    noise = x[:, 0].clone()
    ts = torch.linspace(1, 0, steps + 1).tolist()
    with torch.no_grad():
        for t, t_next in zip(ts[:-1], ts[1:], strict=True):
            x[:, 0] = (1 - t) * first + t * noise  # Book 12's linear path at time t
            x = x + (t_next - t) * model(x, torch.full((len(x),), t))
    x[:, 0] = first
    return x.clamp(-1, 1)


def jump(clips):
    """Median distance in pixels from frame 0's square to frame 1's (data: about 1)."""
    p = videogen.centres(clips)
    return float((p[:, 1] - p[:, 0]).norm(dim=-1).nan_to_num(float("inf")).median())


clips = replace_first(load("scratch"), DATA[:, 0], seed=1)
for name, c in (("data", DATA), ("replacement", clips)):
    report(name, c)
    print(f"{'':>15}  frame 0 to frame 1: {jump(c):.2f} px")
