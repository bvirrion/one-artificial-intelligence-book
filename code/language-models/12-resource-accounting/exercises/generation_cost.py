"""Exercise 6: generating 100 tokens without a cache, predicted from the formula and measured on this laptop."""
import time

import torch
from lab.accounting import flops
from lab.base_model import BASE
from lab.gpt import GPT
from lab.sampling import generate

torch.manual_seed(0)
model = GPT(BASE).eval()
prompt = torch.zeros(1, 28, dtype=torch.long)
work = sum(flops(BASE, min(t, 128))["total"] for t in range(28, 128))
one = flops(BASE, 1)
cached = sum(one["total"] - one["attention"] + 2 * 4 * BASE.d**2 * BASE.layers + 4 * BASE.layers * BASE.d * t
             for t in range(28, 128))
print(f"forward FLOPs for 100 tokens from a prompt of 28: {work:,} recomputing, about {cached:,} with a cache")
generate(model, prompt, 5)
start = time.perf_counter()
generate(model, prompt, 100, temperature=0)
seconds = time.perf_counter() - start
print(f"laptop: {1000 * seconds / 100:.2f} ms per token, {work / seconds / 1e9:.2f} GFLOP/s of forward work")
