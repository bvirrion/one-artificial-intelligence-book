"""Exercise 7: where a 20-step sampler spends its steps, for a latent of standard deviation s."""
import torch
from lab import spacetime, videogen
from lab.stepruns import trained


def train(name):
    return spacetime.train_kind(name, lambda other: trained(__file__, other))


# The training runs: shared with the steps through the cache.
DATA, _ = videogen.moving_squares(64, seed=1)
model = spacetime.video_vae("ae2")
model.load_state_dict(trained(__file__, "ae2")["state"])
with torch.no_grad():
    z = model.eval().encode(DATA)[0]
starts = torch.linspace(1, 0, 21)[:-1]  # the times at which the 20 steps start
for label, s in (("scaled latent", 1.0), ("latent times 10", 10 * float(z.std()))):
    t_star = s / (1 + s)  # (1 - t) s / t = 1
    above = int((starts > t_star).sum())
    print(f"{label}: std {s:.2f}, signal = noise at t* = {t_star:.3f}, "
          f"{above} of 20 steps above it")
