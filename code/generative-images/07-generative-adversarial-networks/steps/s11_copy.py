import torch
from lab.images import load_fashion
from s08_dcgan import Z, trained


def nearest(x, train, chunk=250):
    """Each image's distance to its nearest training image, 250 images at a time."""
    flat = train.flatten(1)
    parts = [torch.cdist(x[i:i + chunk].flatten(1), flat).min(1)
             for i in range(0, len(x), chunk)]
    return torch.cat([p.values for p in parts]), torch.cat([p.indices for p in parts])


if __name__ == "__main__":
    train, _, test, _ = load_fashion()
    G = trained()[0]
    with torch.no_grad():
        samples = G(torch.randn(2000, Z, generator=torch.Generator().manual_seed(5)))
    d_fake, _ = nearest(samples, train)
    d_real, _ = nearest(test[:2000], train)
    ratio = d_fake.median() / d_real.median()
    print(f"median distance to the nearest training image: samples {d_fake.median():.2f},"
          f" test images {d_real.median():.2f}, ratio {ratio:.3f}")
    closer = int((d_fake < d_real.min()).sum())
    print(f"closest sample {d_fake.min():.2f}, closest test image {d_real.min():.2f};"
          f" samples closer than any test image: {closer}")
