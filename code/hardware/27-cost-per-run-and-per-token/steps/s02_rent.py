"""The run's cost at published on-demand prices: on H100s, and on A100s, which rent for less an
hour but deliver less arithmetic; the A100's hours scale by the ratio of dense peaks."""
from inputs import LLAMA, PEAK, PRICE_HOUR

flops = 6 * LLAMA["params"] * LLAMA["tokens"]
for name in ("H100", "A100"):
    low, high = (flops / (mfu * PEAK[name]) / 3600 for mfu in (0.43, 0.38))
    price = PRICE_HOUR[name]
    print(f"{name} at ${price}/h: {low / 1e6:5.1f}-{high / 1e6:5.1f}M GPU-hours, "
          f"${low * price / 1e6:5.1f}-{high * price / 1e6:5.1f}M")
card = LLAMA["gpu_hours"] * PRICE_HOUR["H100"]
print(f"H100, the model card's 30.84M hours: ${card / 1e6:.1f}M")
