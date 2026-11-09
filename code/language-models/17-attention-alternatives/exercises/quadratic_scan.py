"""Exercise 7: the selective scan without a loop. With L_t the running sum of log a, the state is
h_t = sum over s <= t of exp(L_t - L_s) added_s: a T x T matrix of decays, like attention's."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mixers import Selective  # noqa: E402


def quadratic(layer, x):
    a, added, c, u = layer.inputs(x)  # (B, T, d, n) twice, (B, T, n), (B, T, d)
    L = a.log().cumsum(1)
    T = x.shape[1]
    keep = torch.ones(T, T).tril().bool()[None, :, :, None, None]  # s <= t
    decay = torch.where(keep, (L[:, :, None] - L[:, None, :]).clamp(max=0).exp(), 0.0)
    h = (decay * added[:, None]).sum(2)  # (B, T, d, n)
    y = (h * c[:, :, None, :]).sum(-1) + layer.skip * u
    return layer.out(y * torch.nn.functional.silu(layer.gate(x)))


def best_time(f, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - start)
    return best


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = Selective(64)
    print("    T   largest difference   laptop ms: loop  quadratic")
    for T in (16, 64, 256):
        x = torch.randn(4, T, 64)
        with torch.no_grad():
            gap = (quadratic(layer, x) - layer(x)).abs().max().item()
            runs = (layer, lambda z: quadratic(layer, z))
            loop, quad = (1000 * best_time(lambda f=f, x=x: f(x)) for f in runs)
        print(f"{T:5d} {gap:20.1e} {loop:17.1f} {quad:10.1f}")
