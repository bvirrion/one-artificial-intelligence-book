"""What moves the cost of owning the run: each input of the ownership model alone moved a
quarter down and up with lab.perfmodel's sensitivity, largest swing first."""
from inputs import ENERGY_PRICE, LIFE_YEARS, LLAMA, PEAK, PUE, PURCHASE, SERVER_SHARE_W
from lab.perfmodel import sensitivity

FLOPS = 6 * LLAMA["params"] * LLAMA["tokens"]


def run_cost(mfu, purchase, life, used, energy_price):
    hours = FLOPS / (mfu * PEAK["H100"]) / 3600
    hour = purchase / (life * 8760 * used) + SERVER_SHARE_W / 1000 * PUE * energy_price
    return hours * hour / 1e6


base = {"mfu": 0.41, "purchase": PURCHASE, "life": LIFE_YEARS, "used": 0.8,
        "energy_price": ENERGY_PRICE}
print(f"base: ${run_cost(**base):.1f}M")
swings = sensitivity(run_cost, base, spread=0.25)
for name, (low, high) in sorted(swings.items(), key=lambda kv: -abs(kv[1][1] - kv[1][0])):
    swing = abs(high - low)
    print(f"{name:13} x0.75 ${low:5.1f}M   x1.25 ${high:5.1f}M   swing ${swing:4.1f}M")
