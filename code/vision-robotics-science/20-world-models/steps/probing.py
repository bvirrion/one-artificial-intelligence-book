"""What a latent knows: least-squares maps from a world model's latents to the cosine and sine
of the angle and to the speed.

    probe(world, train, test) -> R^2 of the three on the test episodes
"""
import numpy as np
import torch


def latents(world, d):
    pics = torch.as_tensor(d["pictures"])
    pairs = torch.stack([pics[:, t:t + 2] for t in range(pics.shape[1] - 1)], 1).flatten(0, 1)
    with torch.no_grad():
        return world.posterior(pairs)[0].numpy()


def targets(d):
    s = d["states"][:, 1:].reshape(-1, 2)
    return np.stack([np.cos(s[:, 0]), np.sin(s[:, 0]), s[:, 1]], 1)


def probe(world, train, test):
    """R^2 of each target on the test episodes."""
    x, y = latents(world, train), targets(train)
    x1 = np.c_[x, np.ones(len(x))]
    w = np.linalg.lstsq(x1, y, rcond=None)[0]
    xt, yt = latents(world, test), targets(test)
    residual = ((np.c_[xt, np.ones(len(xt))] @ w - yt) ** 2).mean(0)
    return 1 - residual / yt.var(0)
