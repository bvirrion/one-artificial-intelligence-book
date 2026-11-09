import sys
from pathlib import Path

from lab.accounting import parameters
from lab.gpt import GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import GPT2, PUBLISHED  # noqa: E402

c = GPT2
V, d, N, T = c["vocab_size"], c["n_embd"], c["n_layer"], c["n_positions"]
ours = parameters(GPTConfig(V, d, c["n_head"], N, T))
hub = PUBLISHED["gpt2"]["hub_file"]

other = hub - ours["total"]  # the fudge: whatever is left over
print(f"with other = {other:,}: total {ours['total'] + other:,}, "
      f"difference {ours['total'] + other - hub}")

fixes = [  # each read in the released code, not inferred from the total
    ("head is the token table: h @ wte^T", -V * d),
    ("q, k, v and out have biases", N * 4 * d),
    ("the file stores 12 masks of 1024x1024", N * T * T),
]
total = ours["total"]
print(f"{'chapter 12 formula':40s} {'':>12s} {total:13,}")
for why, change in fixes:
    total += change
    print(f"{why:40s} {change:+12,} {total:13,}")
print(f"Hub file {hub:,}: difference {total - hub}")
