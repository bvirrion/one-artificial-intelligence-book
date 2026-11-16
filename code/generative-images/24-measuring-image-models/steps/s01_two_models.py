import torch
import torch.nn.functional as F
from lab.genmetrics import fid_from_features
from lab.genzoo import fashion_classifier, fashion_vae
from lab.images import load_fashion

TRAIN_ALL, TRAIN_Y, REF, REF_Y = load_fashion()  # the 10,000 test images are the reference
TRAIN, HELD, HELD_Y = TRAIN_ALL[:50_000], TRAIN_ALL[50_000:], TRAIN_Y[50_000:]
BLUR = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 16


def vae(n, seed=0, beta=1.0, tau=1.0):
    """n samples of chapter 6's VAE, with the latents scaled by tau."""
    model, g = fashion_vae(beta), torch.Generator().manual_seed(seed)
    with torch.no_grad():
        return model.mean(model.decode(tau * torch.randn((n, 4, 7, 7), generator=g)))


def model_a(n, seed=0):
    """Mostly right: unseen real images, about a third of them replaced by VAE samples."""
    g = torch.Generator().manual_seed(seed)
    real = HELD[torch.randperm(len(HELD), generator=g)[:n]]
    return torch.where(torch.rand(n, 1, 1, 1, generator=g) < 0.32, vae(n, seed + 1), real)


def model_b(n, seed=0):
    """A little wrong everywhere: unseen real images, every one blurred."""
    g = torch.Generator().manual_seed(seed)
    return F.conv2d(HELD[torch.randperm(len(HELD), generator=g)[:n]], BLUR, padding=1)


def features(images, depth=3, net=None):
    return (net or fashion_classifier()).embed(images, depth)


def fid(images, depth=3, net=None):
    """FID on our Fashion-MNIST classifier's features, against the 10,000 reference images."""
    return fid_from_features(features(REF, depth, net), features(images, depth, net))


if __name__ == "__main__":
    print(f"classifier test accuracy {fashion_classifier().report['test_accuracy']:.3f}")
    for name, make in (("model A (a third VAE)", model_a), ("model B (blurred)", model_b)):
        print(f"{name:22}: FID with 500 samples {fid(make(500)):6.1f}")
