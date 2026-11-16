"""Exercise 8: walk from one test image to another, in pixels and through the latents of two
first stages, and count how many of the nine images in between the reader is sure of."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_classifier, fashion_vae
from lab.images import load_fashion
from s02_first_stage import BETA, decode, encode

x, reader = load_fashion()[2][:400], fashion_classifier()
a, b = x[:200], x[200:]
w = torch.linspace(0.1, 0.9, 9)


def walk(vae):
    return lambda t: decode(vae, (1 - t) * encode(vae, a) + t * encode(vae, b))


for name, path in (("pixels", lambda t: (1 - t) * a + t * b),
                   (f"latents, beta {BETA}", walk(fashion_vae(BETA))),
                   ("latents, beta 1.0", walk(fashion_vae(1.0)))):
    sure = torch.stack([(reader.probs(path(t)).max(1).values >= 0.9).float() for t in w])
    print(f"{name:19}: reader sure of {sure.mean():.3f} of the in-between images;"
          f" at the midpoint {sure[4].mean():.3f}")
