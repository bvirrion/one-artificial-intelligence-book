"""Exercise 8: the US in 2030 if it keeps the IEA's 2024 share of the world, set against the
LBNL growth rates."""
from common import step

s = step("s04_power.py")
share = next(float(r["value"]) for r in s["rows"] if r["scope"].startswith("US share")) / 100
world_2024, world_2030 = s["twh"]["IEA", "2024"][0], s["twh"]["IEA", "2030"][0]
us_2023 = s["twh"]["LBNL", "2023"][0]
print(f"IEA US 2024 ({share:.0%} of {world_2024:.0f}): {share * world_2024:.0f} TWh against LBNL 2023:"
      f" {us_2023:.0f} TWh")
us_2030 = share * world_2030
print(f"{share:.0%} of {world_2030:.0f} TWh = {us_2030:.0f} TWh in 2030")
print(f"from LBNL's {us_2023:.0f} TWh in 2023: {s['growth'](us_2023, us_2030, 7):.1%} a year")
for end in s["twh"]["LBNL", "2028"]:
    rate = s["growth"](us_2023, end, 5)
    print(f"LBNL's {rate:.1%} a year carried to 2030: {us_2023 * (1 + rate) ** 7:,.0f} TWh")
