"""Exercise 24.1: the energy of each GPU at its maximum power, at three electricity prices,
against its listed hourly price. The electricity prices are assumed."""
from common import step

for gpu in step("s04_hardware.py")["gpus"]().values():
    watts, hourly = float(gpu["tdp_w"]), float(gpu["price_gpu_hour"])
    for kwh in (0.05, 0.10, 0.20):
        energy = watts / 1000 * kwh
        print(f"{gpu['name']:13} {watts:3.0f} W at ${kwh:.2f}/kWh: ${energy:.3f} an hour, "
              f"{energy / hourly:4.1%} of ${hourly:.2f}")
