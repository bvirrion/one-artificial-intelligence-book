import torch
from s03_collapse import cached, d_nonsat, mlp
from torch import nn
from torch.func import functional_call
from torch.nn.functional import logsigmoid
from torch.nn.utils.parametrizations import spectral_norm


def gp_loss(D, real, fake, g, weight=10.0):
    """WGAN-GP (chapter 8): the critic's loss with the penalty on interpolates."""
    e = torch.rand(len(real), 1, generator=g)
    x = (e * real + (1 - e) * fake).requires_grad_(True)
    grad = torch.autograd.grad(D(x).sum(), x, create_graph=True)[0]
    return D(fake).mean() - D(real).mean() + weight * ((grad.norm(dim=1) - 1) ** 2).mean()


def r1_loss(D, real, fake, g, gamma=0.1):
    x = real.requires_grad_(True)
    grad = torch.autograd.grad(D(x).sum(), x, create_graph=True)[0]
    return d_nonsat(D, real, fake, g) + gamma / 2 * (grad ** 2).sum(1).mean()


class MinibatchStd(nn.Module):
    """One more feature: the batch's standard deviation, averaged over features."""
    def forward(self, h):
        return torch.cat([h, h.std(0).mean().expand(len(h), 1)], 1)


def unrolled(k=5, lr=0.01):
    """The generator's loss against the discriminator after k more SGD steps of its own."""
    def loss(D, fake, real):
        params = dict(D.named_parameters())
        for _ in range(k):
            d = (-logsigmoid(functional_call(D, params, real)).mean()
                 - logsigmoid(-functional_call(D, params, fake)).mean())
            grads = torch.autograd.grad(d, list(params.values()), create_graph=True)
            params = {n: p - lr * g for (n, p), g in zip(params.items(), grads, strict=True)}
        return -logsigmoid(functional_call(D, params, fake)).mean()
    return loss


def sn_mlp(seed):
    D = mlp(2, 128, 1, seed)
    for i in (0, 2, 4):
        spectral_norm(D[i])
    return D


FIXES = {"WGAN-GP": {"d_loss": gp_loss, "g_loss": lambda D, fake, real: -D(fake).mean()},
         "spectral norm": lambda s: {"D": sn_mlp(s + 1)},
         "R1, 0.1": {"d_loss": r1_loss},
         "TTUR, D rate x4": {"d_lr": 4e-3},
         "minibatch std": lambda s: {"D": mlp(2, 128, 1, s + 1, extra=MinibatchStd())},
         "unrolled, 5 steps": {"g_loss": unrolled()},
         "batch 1024": {"n": 1024}}

if __name__ == "__main__":
    for name, runs in cached(__file__, FIXES).items():
        print(f"{name:18s}", " ".join(f"{m:2d}/{q:.2f}" for m, q in runs))
