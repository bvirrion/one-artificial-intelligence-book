"""Exercise 5: the feature-matching generator loss on chapter 7's collapsing ring set-up: match the
mean of the discriminator's last hidden layer on real and generated points."""
import _path  # noqa: F401
from s07_r1 import RING, nonsat_d, nonsat_g, train_gan

state = {}


def hidden(D, x):
    return D[:4](x)  # everything but the last linear layer


def feature_matching(D, fake):
    real = RING.sample(len(fake), state["g"])
    return ((hidden(D, real).mean(0) - hidden(D, fake).mean(0)) ** 2).sum()


def d_loss(D, real, fake, g):
    state["g"] = g
    return nonsat_d()(D, real, fake, g)


for name, g_loss in (("non-saturating", nonsat_g), ("feature matching", feature_matching)):
    log = train_gan(d_loss, g_loss)[1]
    print(f"{name:16s}: modes every 1,000 steps", " ".join(str(r["modes"]) for r in log),
          f"; on a cluster {log[-1]['quality']:.2f}")
