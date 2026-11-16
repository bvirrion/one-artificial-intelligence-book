import json
import sys
import time
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s05_train import nll_bits, train
from s06_centre import sample
from s09_gated import GatedPixelCNN

HERE = Path(__file__).resolve()
STEM = "gi02-fashion-" + fingerprint(HERE, HERE.parent / "s09_gated.py")


def fashion(n_train=20000, n_test=2000):
    """Fashion-MNIST at 28x28, quantised to 8 grey levels."""
    tx, _, vx, _ = load_fashion()
    q = lambda x: (x * 255).round().long() // 32  # noqa: E731
    return q(tx[:n_train]), q(vx[:n_test])


def make():
    model = GatedPixelCNN(levels=8, layers=6)
    start = time.perf_counter()
    train(model, fashion()[0], steps=1500, batch=32)
    atomic_save(model.state_dict(), Path(sys.argv[2]) / f"{STEM}.pt")
    atomic_json({"seconds": time.perf_counter() - start}, Path(sys.argv[2]) / f"{STEM}.json")


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    make()
elif __name__ == "__main__":
    cache = cached_run(STEM, [sys.executable, str(HERE), "--train", str(cache_dir())])
    model = GatedPixelCNN(levels=8, layers=6)
    model.load_state_dict(torch.load(cache / f"{STEM}.pt"))
    _, test = fashion()
    with torch.no_grad():
        bits = sum(nll_bits(model, test[i:i + 500]) for i in range(0, 2000, 500)) / 4
    print(f"Fashion-MNIST, 8 levels: test {bits:.3f} bits per pixel (uniform 3.000)")
    seconds = json.loads((cache / f"{STEM}.json").read_text())["seconds"]
    print(f"training: 1500 steps, {seconds:.0f} s")
    start = time.perf_counter()
    sample(model, 4, torch.Generator().manual_seed(0), size=28)
    print(f"sampling 4 images: 784 forward passes, {time.perf_counter() - start:.1f} s")
