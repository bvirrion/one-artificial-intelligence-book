import torch
from s04_cfm import trained
from s07_sample import quality, sample


def spread(x):
    return f"radius {float(x.norm(dim=1).mean()):.2f}, sd {float(x.std(0).mean()):.2f}"


if __name__ == "__main__":
    noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    model, _ = trained()
    x = sample(model, noise, 100)
    print("velocity, t from 1 to 0:", quality(x) + ";", spread(x))
    slip, _ = trained(target="x0")
    x = sample(slip, noise, 100)
    print("end point as velocity:  ", quality(x) + ";", spread(x))

    def backwards(x, t):  # the right field, integrated from t = 0 to t = 1
        return -model(x, 1 - t)

    x = sample(backwards, noise, 100)
    print("velocity, t from 0 to 1:", quality(x) + ";", spread(x))
    print("the starting noise:     ", quality(noise) + ";", spread(noise))
