"""Exercise 7: a check to run before training a latent model. It fails when the latents, as
the diffusion model will see them, have a variance far from 1 overall or in one channel."""
import math

import _path  # noqa: F401
from s02_first_stage import latents

LIMIT = 0.5  # largest |log variance| allowed, overall and per channel: a factor of 1.65


def check(z):
    overall = round(math.log(float(z.var())), 3) + 0.0  # no "-0.000"
    channels = [math.log(float(z[:, c].var())) for c in range(z.shape[1])]
    worst = max(channels, key=abs)
    return overall, worst, abs(overall) <= LIMIT and abs(worst) <= LIMIT


if __name__ == "__main__":
    for beta in (0.0, 0.001, 0.01):
        z = latents(beta)
        for name, data in (("raw", z), ("scaled", z / z.std())):
            overall, worst, ok = check(data)
            print(f"beta {beta:5} {name:6}: log variance {overall:+.3f} overall,"
                  f" worst channel {worst:+.3f}: {'pass' if ok else 'FAIL'}")
