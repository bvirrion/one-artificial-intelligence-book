"""The KL term: the latent of a plain autoencoder against a VAE's, before diffusion uses it."""
import torch
from lab import spacetime, videogen
from lab.stepruns import trained
from lab.vae import gaussian_kl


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


for name in ("ae2", "vae2"):
    model = autoencoder(name)
    with torch.no_grad():
        mean, logvar = model.encode(DATA)
        rec = model.decode(mean).clamp(-1, 1)
    kl = gaussian_kl(mean, logvar).sum(dim=(1, 2, 3, 4)).mean()
    print(f"{name}: latent mean {mean.mean():+.2f}, std {mean.std():.2f}, "
          f"range [{mean.min():.1f}, {mean.max():.1f}]; KL {kl:.0f} nats a clip; "
          f"reconstruction error {(rec - DATA).pow(2).mean().sqrt():.3f}")
