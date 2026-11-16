import torch
from lab.genzoo import fashion_vae
from lab.images import load_fashion


def means_and_labels(model, n=5000):
    """Encoder means of the first n test images, as 196 numbers each, and their classes."""
    _, _, vx, vy = load_fashion()
    with torch.no_grad():
        return model.encode(vx[:n])[0].flatten(1), vy[:n]


def pca(points, k=2):
    """The top k principal directions of the rows, and the share of variance they hold."""
    centred = points - points.mean(0)
    _, s, v = torch.linalg.svd(centred, full_matrices=False)
    return points.mean(0), v[:k], float((s[:k] ** 2).sum() / (s**2).sum())


if __name__ == "__main__":
    model = fashion_vae(beta=1.0)
    means, labels = means_and_labels(model)
    centre, axes, share = pca(means)
    prior = torch.randn(len(means), 196, generator=torch.Generator().manual_seed(2))
    print(f"two principal directions hold {share:.1%} of the variance of the encoder means")
    for name, z in (("encoder means", means), ("prior draws", prior)):
        flat = (z - centre) @ axes.T
        print(f"{name:13s}: length {z.norm(dim=1).mean():5.2f},"
              f" spread along the two directions {flat.std(0)[0]:.2f}, {flat.std(0)[1]:.2f}")
    sd = means.std(0)
    print(f"spread of the means per latent number: {(sd < 0.1).sum()} below 0.1,"
          f" {(sd > 0.5).sum()} above 0.5, largest {sd.max():.2f}")
