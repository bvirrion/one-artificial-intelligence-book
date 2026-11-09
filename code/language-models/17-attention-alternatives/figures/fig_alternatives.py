"""Chart data for chapter 17: time per token against length (measured on the laptop, best of
three), memory kept at generation against length (counted), copy accuracy (cached runs)."""
import csv
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name
LENGTHS = (64, 128, 256, 512, 1024, 2048, 4096)


def per_token_us(layer, T, repeats=3):
    x, best = torch.randn(1, T, 64), float("inf")
    with torch.no_grad():
        for _ in range(repeats):
            start = time.perf_counter()
            layer(x)
            best = min(best, time.perf_counter() - start)
    return 1e6 * best / T


def main(timing=True) -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from copy_mixers import BACK, table
    from lab.gpt import CausalSelfAttention, GPTConfig
    from mixers import RWKV, SSM, Selective

    OUT.mkdir(parents=True, exist_ok=True)
    if timing:
        torch.manual_seed(0)
        with open(OUT / "time.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["T", "attention", "ssm", "selective", "rwkv"])
            for T in LENGTHS:
                layers = (CausalSelfAttention(GPTConfig(528, 64, 4, 1, T)), SSM(64), Selective(64), RWKV(64))
                writer.writerow([T] + [f"{per_token_us(layer, T):.2f}" for layer in layers])
    d = 64
    with open(OUT / "memory.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["T", "attention", "hybrid", "selective", "rwkv"])
        for T in (2**k for k in range(6, 18)):
            writer.writerow([T, 2 * 2 * d * T * 4, 2 * d * T * 4 + d * 8 * 4, 2 * d * 8 * 4, 2 * 4 * d * 4])
    copies = table()
    with open(OUT / "copy.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["back"] + list(copies))
        for back in BACK:
            writer.writerow([back] + [f"{copies[kind][str(back)]:.3f}" for kind in copies])


if __name__ == "__main__":
    main(timing="--no-timing" not in sys.argv)
