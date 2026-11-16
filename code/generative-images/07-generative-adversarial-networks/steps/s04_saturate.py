import torch
from s01_1d import g_loss
from s02_optimal import train_discriminator
from torch import nn


def affine_generator(shift):
    """G(z) = z + shift, with parameters that can learn: q = N(shift, 1)."""
    G = nn.Linear(1, 1)
    with torch.no_grad():
        G.weight.fill_(1.0)
        G.bias.fill_(shift)
    return G


def gradient_norm(G, D, saturating, z):
    G.zero_grad()
    g_loss(D, G(z), saturating).backward()
    return torch.cat([p.grad.flatten() for p in G.parameters()]).norm().item()


if __name__ == "__main__":
    z = torch.randn(4096, 1, generator=torch.Generator().manual_seed(3))
    print("generator  D on its samples   gradient norm: minimax   non-saturating")
    for shift in (-1.0, -2.5, -4.0, -6.0):
        G = affine_generator(shift)
        D = train_discriminator(lambda n, g, G=G: G(torch.randn(n, 1, generator=g)).detach())
        with torch.no_grad():
            d_fake = torch.sigmoid(D(G(z))).mean()
        sat, nonsat = gradient_norm(G, D, True, z), gradient_norm(G, D, False, z)
        print(f"N({shift:4.1f}, 1) {d_fake:15.5f} {sat:23.5f} {nonsat:16.5f}")
