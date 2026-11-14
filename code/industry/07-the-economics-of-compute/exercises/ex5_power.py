"""Exercise 5: the five-year TCO with the best stated fleet PUE and with the commercial price
of electricity, and power's share of the total."""
from common import step

s = step("s07_tco.py")
cases = {"as in s07": {}, "PUE 1.09": {"pue": s["inputs"]["pue_best_fleet"]},
         "commercial price 14.47c": {"electricity_price": 0.1447}}
for name, change in cases.items():
    parts, total = s["tco_per_hour"](5, dict(s["inputs"], **change))
    print(f"{name:24} power ${parts['power']:.3f}, total ${total:.2f}, "
          f"power {parts['power'] / total:.1%} of it")
