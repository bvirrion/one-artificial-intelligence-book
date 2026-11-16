"""A transformer denoiser with joint attention over all the tubelets of a clip, trained."""
import torch
from lab import spacetime, videogen
from lab.stepruns import trained


def train(name):
    return spacetime.train_kind(name, lambda other: trained(__file__, other))


# The training runs: 2 to 8 min a model on one thread, once, then from the cache.
DATA, _ = videogen.moving_squares(64, seed=1)  # held-out clips, as in chapter 2


def report(name, clips):
    err = videogen.track_error(clips)
    q = err.nan_to_num(float("inf")).quantile(torch.tensor([0.25, 0.5, 0.75]),
                                              interpolation="lower")
    print(f"{name:>15}: track error quartiles {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f} px; "
          f"{videogen.square_frames(clips).float().mean():4.0%} square frames")


def denoiser(name):
    """The trained model, and its mean loss over the last 100 training steps."""
    run = trained(__file__, name)
    model = spacetime.denoiser(name)
    model.load_state_dict(run["state"])
    return model.eval(), sum(run["losses"][-100:]) / 100


report("data", DATA)
model, loss = denoiser("narrow")  # tubelets (2, 4, 4), joint attention, tokens of width 64
report("narrow", videogen.sample(model, 64, seed=1))
print(f"{'':>15}  training loss at the end {loss:.3f}")
