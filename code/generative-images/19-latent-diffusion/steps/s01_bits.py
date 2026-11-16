import torch
from lab.genzoo import fashion_classifier, fashion_vae
from lab.images import load_fashion
from lab.vae import gaussian_kl

BETAS = (0.0, 0.001, 0.01, 0.25, 1.0, 4.0)


def report(vae, x, reader):
    """Rate (nats per image), distortion (squared pixel error) and the share of rebuilt
    images that the reader puts in the same class as the originals."""
    with torch.no_grad():
        mean, logvar = vae.encode(x)
        rebuilt = vae.mean(vae.decode(mean))
    rate = float(gaussian_kl(mean, logvar).sum((1, 2, 3)).mean())
    same = reader.probs(rebuilt).argmax(1) == reader.probs(x).argmax(1)
    return rate, float(((rebuilt - x) ** 2).mean()), float(same.float().mean())


if __name__ == "__main__":
    x, reader = load_fashion()[2][:2000], fashion_classifier()
    print(" beta    rate (nats)  squared error  same class")
    for beta in BETAS:
        rate, error, same = report(fashion_vae(beta), x, reader)
        print(f"{beta:5}  {rate:11.1f}  {error:13.4f}  {same:10.3f}")
