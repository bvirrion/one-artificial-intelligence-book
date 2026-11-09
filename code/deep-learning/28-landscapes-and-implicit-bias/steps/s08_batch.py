from pathlib import Path

import torch
from lab.runcache import cache_dir, fingerprint
from s01_path import accuracy, f, flat, mlp, x, y
from s04_power import hvp_at
from s05_sign import top

STEPS = Path(__file__).parent
BATCHES, SEEDS = (16, 64, 256, 1_400), (0, 1, 2)


def run(batch, seed, lr=0.2, target=0.02):
    """Gradient descent in shuffled batches, epoch by epoch, until the training loss is
    below target: the parameters and the epochs, kept in the lab cache."""
    key = fingerprint(STEPS / "s08_batch.py", STEPS / "s01_path.py", batch, seed, lr, target)
    path = cache_dir() / f"dl28-batch-{key}.pt"
    if not path.exists():
        model, g, epochs = mlp(seed), torch.Generator().manual_seed(seed), 0
        theta = flat(model)
        while f(model, theta) > target:
            for idx in torch.randperm(len(x), generator=g).split(batch):
                step = torch.func.grad(f, argnums=1)(model, theta, x[idx], y[idx])
                theta = theta - lr * step
            epochs += 1
        torch.save({"theta": theta, "epochs": epochs}, path)
    saved = torch.load(path, weights_only=True)
    return saved["theta"], saved["epochs"]


if __name__ == "__main__":
    print("batch   seed   epochs   training loss   top eigenvalue   test accuracy")
    for batch in BATCHES:
        for seed in SEEDS:
            theta, epochs = run(batch, seed)
            model = mlp()
            sharp = top(hvp_at(model, theta), len(theta))
            print(f"{batch:5,d}{seed:7d}{epochs:9,d}{f(model, theta):16.4f}{sharp:17.2f}"
                  f"{accuracy(model, theta):16.3f}")
