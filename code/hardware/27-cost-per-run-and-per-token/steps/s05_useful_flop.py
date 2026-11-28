"""Cost per useful FLOP: the dollars of an hour over the model FLOPs it does, at the published
range of utilisation and at the card's effective one; renting, and owning at 80 % use."""
from inputs import ENERGY_PRICE, LIFE_YEARS, PEAK, PRICE_HOUR, PUE, PURCHASE, SERVER_SHARE_W

own = PURCHASE / (LIFE_YEARS * 8760 * 0.8) + SERVER_SHARE_W / 1000 * PUE * ENERGY_PRICE
print(f"dollars per 10^18 useful FLOPs on H100s   rent $4.59/h   own ${own:.2f}/h")
for name, mfu in (("MFU 0.43", 0.43), ("MFU 0.38", 0.38), ("model card, 0.345", 0.345)):
    flops_hour = mfu * PEAK["H100"] * 3600 / 1e18
    print(f"{name:20}                      {PRICE_HOUR['H100'] / flops_hour:6.2f}"
          f"         {own / flops_hour:6.2f}")
