import torch
from lab.genmetrics import fid_from_features
from lab.genzoo import fashion_classifier, fashion_vae
from s01_acceptance import data
from s06_aggregate import posterior_draws


def decode(model, z):
    with torch.no_grad():
        return model.mean(model.decode(z.view(-1, *model.latent_shape(28))))


def judge(reader, samples, reference):
    """The reader's sure share and the Frechet distance to real test images."""
    sure = (reader.probs(samples).max(1).values >= 0.9).float().mean()
    return float(sure), fid_from_features(reader.embed(reference), reader.embed(samples))


if __name__ == "__main__":
    train, _, reference = data()
    reader = fashion_classifier()
    prior = torch.randn(2000, 196, generator=torch.Generator().manual_seed(5))
    print("beta   from N(0, I)          from q(z), training images")
    print("       sure  Frechet        sure  Frechet")
    for beta in (0.25, 1.0, 4.0):
        model = fashion_vae(beta)
        a = judge(reader, decode(model, prior), reference)
        b = judge(reader, decode(model, posterior_draws(model, train[-2000:])), reference)
        print(f"{beta:4.2f} {a[0]:6.3f} {a[1]:8.2f}  {b[0]:10.3f} {b[1]:8.2f}")
