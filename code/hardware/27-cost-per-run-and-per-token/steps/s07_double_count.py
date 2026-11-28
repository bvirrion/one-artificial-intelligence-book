"""Energy added on top of a cloud price that already includes it: the run's rental cost, and the
same run with the facility's energy counted again."""
from inputs import ENERGY_PRICE, LLAMA, PRICE_HOUR, PUE, SERVER_SHARE_W

rent = LLAMA["gpu_hours"] * PRICE_HOUR["H100"]
energy = LLAMA["gpu_hours"] * SERVER_SHARE_W / 1000 * PUE * ENERGY_PRICE
print(f"rent:                      ${rent / 1e6:6.1f}M")
print(f"rent plus energy again:    ${(rent + energy) / 1e6:6.1f}M  (+{energy / rent:.1%}, "
      f"{energy / 1e6:.2f}M counted twice)")
