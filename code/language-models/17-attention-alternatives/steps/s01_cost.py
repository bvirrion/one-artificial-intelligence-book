import sys
import time
from pathlib import Path

import torch
from lab.gpt import CausalSelfAttention, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from mixers import SSM, Selective  # noqa: E402


def seconds(layer, T, repeats=3):
    """Best of a few timed forward passes on one sequence of T tokens."""
    x = torch.randn(1, T, 64)
    best = float("inf")
    with torch.no_grad():
        for _ in range(repeats):
            start = time.perf_counter()
            layer(x)
            best = min(best, time.perf_counter() - start)
    return best


torch.manual_seed(0)
print("    T   attention scores   laptop us per token: attention    ssm  selective")
for T in (64, 256, 1024, 4096):
    layers = (CausalSelfAttention(GPTConfig(528, 64, 4, 1, T)), SSM(64), Selective(64))
    per_token = [1e6 * seconds(layer, T) / T for layer in layers]
    scores = 4 * T * T * 4 / 2**20  # four heads of T x T float32 scores, MiB
    times = "".join(f"{t:{w}.1f}" for t, w in zip(per_token, (31, 7, 11), strict=True))
    print(f"{T:5d} {scores:14.1f} MiB {times}")
