"""The cost of a FLOP from the price list and the data sheet, against what the run's FLOPs
actually cost at the model card's hours: dollars per 10^18 FLOPs on H100s."""
from inputs import LLAMA, PEAK, PRICE_HOUR

price = PRICE_HOUR["H100"]
naive = price / (PEAK["H100"] * 3600) * 1e18
flops = 6 * LLAMA["params"] * LLAMA["tokens"]
actual = LLAMA["gpu_hours"] * price / flops * 1e18
print(f"price over peak:          ${naive:.2f} per 10^18 FLOPs")
print(f"the run, at the card's hours: ${actual:.2f} per 10^18 useful FLOPs, "
      f"{actual / naive:.1f}x")
