"""Exercise 4: the 2012 and 2013 winners with and without outside training data."""
from common import step

s = step("s05_fixed.py")
inside, outside = s["winners"](s["rows"]), s["winners"](s["rows"], outside=True)
for year in (2012, 2013):
    print(f"{year}: provided data {inside[year]:.2%}, outside data allowed {outside[year]:.2%}, "
          f"difference {100 * (inside[year] - outside[year]):.2f} points")
for label, series in (("provided only", inside), ("outside allowed", outside)):
    print(f"{label:15}: 2011 to 2012 the error falls by {series[2011] - series[2012]:.2%}")
