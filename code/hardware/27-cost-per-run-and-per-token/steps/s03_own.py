"""Owning instead of renting: the cost of a GPU-hour from an assumed purchase price spread over
a useful life, divided by the share of hours that do paid work, plus the energy at the facility.
Leaves out the building, the staff, maintenance and the cost of capital."""
from inputs import ENERGY_PRICE, LIFE_YEARS, LLAMA, PRICE_HOUR, PUE, PURCHASE, SERVER_SHARE_W

energy = SERVER_SHARE_W / 1000 * PUE * ENERGY_PRICE
print(f"energy: {SERVER_SHARE_W:.0f} W x PUE {PUE} x ${ENERGY_PRICE}/kWh = ${energy:.3f}/h")
for used in (1.0, 0.8, 0.5):
    capital = PURCHASE / (LIFE_YEARS * 8760 * used)
    hour = capital + energy
    run = LLAMA["gpu_hours"] * hour / 1e6
    print(f"used {used:.0%} of the time: capital ${capital:.2f} + energy = ${hour:.2f} "
          f"a useful hour; the run ${run:5.1f}M")
print(f"renting: ${PRICE_HOUR['H100']:.2f} an hour; the run "
      f"${LLAMA['gpu_hours'] * PRICE_HOUR['H100'] / 1e6:.1f}M")
