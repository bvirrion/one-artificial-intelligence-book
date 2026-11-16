"""Flow matching in the video latent: sample latents, decode them, and time it."""
import time

import torch
from lab import spacetime, videogen
from lab.flowmatch import ode_sample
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


def latent_model(name):
    run = trained(__file__, name)
    model = spacetime.latent_denoiser()
    model.load_state_dict(run["state"])
    return model.eval(), run["scale"]


report("data", DATA)
for name, source in (("latent_vae", "vae2"), ("latent_ae", "ae2"), ("latent_x10", "ae2")):
    model, scale = latent_model(name)
    vae = autoencoder(source)
    start = time.perf_counter()
    with torch.no_grad():
        z = ode_sample(model, (64, 4, 4, 4, 4), torch.Generator().manual_seed(1), 20)
        clips = vae.decode(z / scale).clamp(-1, 1)
    report(name, clips)
    print(f"{'':>15}  scale {scale:.3f}; 64 clips in {time.perf_counter() - start:.2f} s")
pixel = spacetime.denoiser("joint")
pixel.load_state_dict(trained(__file__, "joint")["state"])
start = time.perf_counter()
report("pixel space", videogen.sample(pixel.eval(), 64, seed=1))
print(f"{'':>15}  64 clips in {time.perf_counter() - start:.2f} s")
