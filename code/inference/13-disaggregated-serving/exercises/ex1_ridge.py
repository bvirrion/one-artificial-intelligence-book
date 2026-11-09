"""Exercise 1: the FLOPs per byte of a decode step of the 6.7B model at 16 bits against its batch, at no context and
at 1,024 tokens of context, from s01's formula; and the batch at which it would reach the A100's ridge."""
from lab.accounting import parameters
from lab.gpt import GPTConfig

LLAMA = GPTConfig(32000, 4096, 32, 32, 2048)
RIDGE = 312e12 / 2039e9
p = parameters(LLAMA)
W = p["total"] - p["token"] - p["position"]
L, d = LLAMA.layers, LLAMA.d


def intensity(rows, context):
    flops = rows * (2 * W + 4 * L * d * (context + 0.5))
    nbytes = 2 * (W + rows * 2 * L * d * (context + 1))
    return flops / nbytes


print(f"weights multiplied: {W:,}; ridge {RIDGE:.1f} FLOPs per byte")
for context in (0, 1024):
    row = "  ".join(f"B={b}: {intensity(b, context):.1f}" for b in (1, 16, 64, 256, 1024))
    print(f"context {context:5}: {row}")
    reach = next((b for b in range(1, 100_000) if intensity(b, context) >= RIDGE), None)
    print(f"  smallest batch at the ridge: {reach}; the limit as B grows: "
          f"{(2 * W + 4 * L * d * (context + 0.5)) / (4 * L * d * (context + 1)):.1f}")
