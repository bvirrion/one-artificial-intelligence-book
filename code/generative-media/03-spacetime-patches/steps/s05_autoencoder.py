"""A 3D convolutional autoencoder: 8 x 16 x 16 frames into a 4 x 4 x 4 latent of 4 channels."""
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


ae = autoencoder("ae2")
with torch.no_grad():
    z = ae.encode(DATA)[0]
    rec = ae.decode(z).clamp(-1, 1)
n, m = DATA[0].numel(), z[0].numel()
print(f"clip {tuple(DATA.shape[1:])} = {n:,} numbers -> latent {tuple(z.shape[1:])} = {m} "
      f"numbers, {n // m} times fewer")
print(f"reconstruction: root mean square error {(rec - DATA).pow(2).mean().sqrt():.3f} "
      f"on values in [-1, 1]")
