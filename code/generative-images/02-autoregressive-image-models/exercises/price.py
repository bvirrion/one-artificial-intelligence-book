"""Weekend problem: bits per pixel, bits per image and sampling cost at three sizes.

Fashion-MNIST, average-pooled to 7x7 and 14x14 or kept at 28x28, quantised to 8 levels; the
same network and training as s12_fashion (whose cached 28x28 model is reused). Trainings are
cached, so a second run only measures.
"""
import math
import sys
import time
from pathlib import Path

import _path  # noqa: F401
import torch
from lab.images import load_fashion
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s02_count import bits_per_dim
from s05_train import nll_bits, train
from s09_gated import GatedPixelCNN
from s12_fashion import STEM as STEM28
from torch.nn import functional as F

HERE = Path(__file__).resolve()


def stem(size):
    if size == 28:
        return STEM28
    return f"gi02-price{size}-" + fingerprint(HERE, HERE.parents[1] / "steps/s09_gated.py")


def data(size, n_train=20000, n_test=2000):
    tx, _, vx, _ = load_fashion()
    pool = lambda x: F.avg_pool2d(x, 28 // size) if size < 28 else x  # noqa: E731
    q = lambda x: (pool(x) * 255).round().long() // 32  # noqa: E731
    return q(tx[:n_train]), q(vx[:n_test])


if sys.argv[1:2] == ["--train"]:
    size, out = int(sys.argv[2]), Path(sys.argv[3])
    model = GatedPixelCNN(levels=8, layers=6)
    start = time.perf_counter()
    train(model, data(size)[0], steps=1500, batch=32)
    atomic_save(model.state_dict(), out / f"{stem(size)}.pt")
    atomic_json({"seconds": time.perf_counter() - start}, out / f"{stem(size)}.json")
    sys.exit()

print(" size  independent  gated bits/pixel  bits/image  ms/call  sample s")
for size in (7, 14, 28):
    if size == 28:
        cache = cached_run(STEM28, [sys.executable, str(HERE.parents[1] / "steps/s12_fashion.py"),
                                    "--train", str(cache_dir())])
    else:
        cache = cached_run(stem(size), [sys.executable, str(HERE), "--train", str(size),
                                        str(cache_dir())])
    model = GatedPixelCNN(levels=8, layers=6)
    model.load_state_dict(torch.load(cache / f"{stem(size)}.pt"))
    train_x, test = data(size)
    counts = torch.zeros(size * size, 8).scatter_add_(
        1, train_x.flatten(1).T, torch.ones(size * size, len(train_x))) + 1
    indep = bits_per_dim(counts / counts.sum(1, keepdim=True), test)
    with torch.no_grad():
        bits = sum(nll_bits(model, test[i:i + 500]) for i in range(0, 2000, 500)) / 4
        one = test[:1]
        times = []
        for _ in range(20):
            start = time.perf_counter()
            model(one)
            times.append(time.perf_counter() - start)
    ms = 1000 * min(times)
    calls = size * size
    print(f"{size:5d}  {indep:11.3f}  {bits:16.3f}  {bits * calls:10.1f}  {ms:7.2f}"
          f"  {calls * ms / 1000:8.2f}")
print(f"uniform: {math.log2(8):.3f} bits per pixel")
