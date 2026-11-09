"""Exercises 1-3: parameters, forward FLOPs per token and training memory by formula."""
from lab.accounting import flops, memory_bytes, parameters
from lab.base_model import BASE
from lab.gpt import GPTConfig

cfg = GPTConfig(528, 256, 8, 6, 256)
print(f"d=256 N=6 T=256: {parameters(cfg)}")
per_token = flops(BASE, 128)["total"] / 128
print(f"base forward FLOPs per token at T=128: {per_token:,.0f}; 2 x parameters {2 * parameters(BASE)['total']:,}")
for optimiser in ("adamw", "sgd"):
    print(f"base, B=8, T=128, {optimiser}: {memory_bytes(BASE, 8, 128, optimiser=optimiser)}")
