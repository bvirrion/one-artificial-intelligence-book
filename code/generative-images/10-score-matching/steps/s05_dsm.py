import torch
from s01_true_score import RING
from s02_explicit import errors, train


def dsm(sigma):
    """Denoising score matching: noise the data, and regress on -(x_noisy - x) / sigma^2,
    weighted by sigma^2. One line of loss, no derivatives of the network."""
    def loss(net, x, g):
        z = torch.randn(x.shape, generator=g)
        return ((sigma * net(x + sigma * z) + z) ** 2).sum(1).mean()
    return loss


if __name__ == "__main__":
    for sigma in (0.1, 0.3):
        net = train(dsm(sigma))
        noisy, clean = errors(net, RING.convolved(sigma).score), errors(net)
        print(f"sigma {sigma}: error against the noisy data's score by distance:"
              f" {noisy[0]:.3f} {noisy[1]:.3f} {noisy[2]:.3f};"
              f" against the clean score: {clean[0]:.3f} {clean[1]:.3f} {clean[2]:.3f}")
