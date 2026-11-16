import torch
from s01_1d import real, train
from s02_optimal import train_discriminator
from s04_saturate import affine_generator


def fake_of(G):
    return lambda n, g: G(torch.randn(n, 1, generator=g)).detach()


if __name__ == "__main__":
    for opt_name in ("SGD", "Adam"):
        for saturating, name in ((True, "minimax"), (False, "non-saturating")):
            G = affine_generator(-6.0)
            D = train_discriminator(fake_of(G))
            opt = (torch.optim.SGD(G.parameters(), lr=0.1) if opt_name == "SGD"
                   else torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999)))
            means = []

            def record(step, G=G, means=means):
                if step % 500 == 0:
                    means.append(f"{G.bias.item():5.2f}")

            train(G, D, real, 2000, d_steps=5, saturating=saturating, every=record, opt_g=opt)
            print(f"{opt_name:4s} {name:14s}: generator mean every 500 steps", *means)
