"""Weekend problem: when does the saturating loss stop teaching? The 1D game from generators at
several distances, 600 steps of SGD for the generator, against a discriminator trained first."""
import _path  # noqa: F401
import torch
from s01_1d import real, train
from s02_optimal import train_discriminator
from s04_saturate import affine_generator, gradient_norm
from s05_nonsat import fake_of

z = torch.randn(4096, 1, generator=torch.Generator().manual_seed(3))
print("start     D on samples  minimax grad  moved (600 steps)   non-sat grad  moved")
for shift in (-1.0, -2.0, -3.0, -4.0, -5.0, -6.0):
    row = []
    for saturating in (True, False):
        G = affine_generator(shift)
        D = train_discriminator(fake_of(G))
        with torch.no_grad():
            d_fake = torch.sigmoid(D(G(z))).mean().item()
        grad = gradient_norm(G, D, saturating, z)
        train(G, D, real, 600, d_steps=5, saturating=saturating,
              opt_g=torch.optim.SGD(G.parameters(), lr=0.1))
        row += [grad, G.bias.item() - shift]
    print(f"N({shift:4.1f},1) {d_fake:12.5f} {row[0]:13.5f} {row[1]:18.2f} {row[2]:14.5f} {row[3]:6.2f}")
