"""Compress time more: 2, 4, then all 8 frames into one latent frame. What is lost?"""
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


def autoencoder(name):
    model = spacetime.video_vae(name)
    model.load_state_dict(trained(__file__, name)["state"])
    return model.eval()


for name in ("ae2", "ae4", "ae8"):
    model = autoencoder(name)
    with torch.no_grad():
        z = model.encode(DATA)[0]
        rec = model.decode(z).clamp(-1, 1)
    print(f"{name}: latent {tuple(z.shape[1:])}, "
          f"root mean square error {(rec - DATA).pow(2).mean().sqrt():.3f}")
    report("reconstruction", rec)
