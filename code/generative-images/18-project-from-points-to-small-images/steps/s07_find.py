import torch
from lab.diffusion import prior_kl
from lab.images import load_fashion
from s05_planted import SCHEDULES

LIMIT = 1.0  # nats per image that the last step may keep about the image


def prior_test(schedule, x0):
    """Before any training: KL(q(x_T | x_0) || N(0, I)) on real images, in nats per image."""
    kl = prior_kl(schedule, x0.double())
    return float(kl.mean()), float(kl.mean()) <= LIMIT


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    train = load_fashion()[0]
    x0 = train[torch.randint(len(train), (1000,), generator=g)] * 2 - 1
    for name, s in SCHEDULES.items():
        kl, ok = prior_test(s, x0)
        print(f"{name:31}: prior KL {kl:9.3f} nats per image, {kl / 784:.2e} per pixel"
              f"  {'pass' if ok else 'FAIL'}")
