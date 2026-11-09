"""Our run against a published one, by arithmetic only. Nothing here is reproduced."""
from lab.accounting import flops, parameters
from lab.gpt import GPTConfig

ours = GPTConfig(528, d=64, heads=4, layers=2, block_size=64)
P, D = parameters(ours)["total"], 2000 * 16 * 64  # our model, and the tokens it trained on
SECONDS = 44.3  # our train stage on the laptop (s11, rounded)
BYTES_PER_TOKEN = 2.09  # compressed crawl bytes per kept token (s11)
P_PUB, D_PUB = 65.2e9, 1.4e12  # LLaMA-65B: parameters and training tokens, as its paper states

per_token = 3 * flops(ours, T=64)["total"] / 64  # a training step costs about three forward passes
print(f"our model: {P:,} parameters, {D:,} tokens, {per_token:,.0f} FLOPs per token ({per_token / P:.1f} P)")
rate = per_token * D / SECONDS
print(f"the laptop trained at {rate / 1e9:.2f} GFLOP/s")
big = 6 * P_PUB * D_PUB
print(f"published run: 6 P D = {big:.2e} FLOPs, {big / (per_token * D):.1e} times ours")
print(f"at the laptop's rate: {big / rate / 3.156e7:,.0f} years")
print(f"crawl to keep at our ratio: {D_PUB * BYTES_PER_TOKEN / 1e12:.1f} TB compressed, against our 7.6 MB")
