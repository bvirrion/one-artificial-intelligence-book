"""Exercise 27.3: the cost of a useful H100-hour owned, for useful lives of 3 to 6 years and
three shares of hours used, against the rental price. The purchase price is assumed."""
import common  # noqa: F401
from inputs import ENERGY_PRICE, PRICE_HOUR, PUE, PURCHASE, SERVER_SHARE_W

energy = SERVER_SHARE_W / 1000 * PUE * ENERGY_PRICE
print(f"life   used 100%   used 80%   used 50%   (rent ${PRICE_HOUR['H100']:.2f})")
for life in (3, 4, 5, 6):
    row = [PURCHASE / (life * 8760 * used) + energy for used in (1.0, 0.8, 0.5)]
    print(f"{life} yr   " + "   ".join(f"${x:8.2f}" for x in row))
used = (PURCHASE / (5 * 8760)) / (PRICE_HOUR["H100"] - energy)
print(f"owning for 5 years costs the rental price at {used:.1%} of hours used")
