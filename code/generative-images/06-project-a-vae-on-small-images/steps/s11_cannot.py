import torch
from lab.genzoo import fashion_classifier, fashion_vae
from s01_acceptance import data
from s08_ex_post import fitted_prior, mixture_samples
from s10_acceptance_run import BETA

NAMES = ("T-shirt", "trouser", "pullover", "dress", "coat",
         "sandal", "shirt", "sneaker", "bag", "boot")


def edges(x):
    """Mean absolute difference between horizontal neighbours: sharp edges score high."""
    return float((x[..., 1:] - x[..., :-1]).abs().mean())


def fine_share(x, cut=7):
    """Share of the image's energy (mean removed) above `cut` cycles per image."""
    f = torch.fft.fft2(x - x.mean((-2, -1), keepdim=True)).abs() ** 2
    k = torch.fft.fftfreq(28) * 28
    high = (k[:, None] ** 2 + k[None, :] ** 2).sqrt() > cut
    return float(f[..., high].sum() / f.sum())


if __name__ == "__main__":
    _, test, _ = data()
    model = fashion_vae(BETA)
    with torch.no_grad():
        rebuilds = model.reconstruct(test)
    samples = mixture_samples(model, fitted_prior(model))
    print("              edge strength  energy above 7 cycles")
    for name, x in (("test images", test), ("rebuilds", rebuilds), ("samples", samples)):
        print(f"{name:13s} {edges(x):13.4f} {fine_share(x):22.4f}")
    reader = fashion_classifier()
    real = torch.bincount(reader.probs(test).argmax(1), minlength=10) / len(test)
    fake = torch.bincount(reader.probs(samples).argmax(1), minlength=10) / len(samples)
    print("class      " + " ".join(f"{n[:7]:>7s}" for n in NAMES))
    print("test       " + " ".join(f"{v:7.3f}" for v in real))
    print("samples    " + " ".join(f"{v:7.3f}" for v in fake))
