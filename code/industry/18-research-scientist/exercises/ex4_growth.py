"""Exercise 4: if NeurIPS submissions kept their growth of 2020-2025, how many would 2030 bring,
and how many reviewers at the 2025 ratio?"""
from common import step

s = step("s04_venues.py")
nips = [r for r in s["rows"] if r["venue"] == "NeurIPS" and r["submissions"]]
first, last = nips[0], nips[-1]
g = (int(last["submissions"]) / int(first["submissions"])) ** (1 / (int(last["year"]) - int(first["year"]))) - 1
ratio = int(last["reviewers"]) / int(last["submissions"])
for year in (2026, 2028, 2030):
    sub = int(last["submissions"]) * (1 + g) ** (year - int(last["year"]))
    print(f"{year}: {sub:9,.0f} submissions, {sub * ratio:9,.0f} reviewers at {ratio:.2f} per paper")
print(f"growth used: {g:.1%} a year; 2025 to 2026 at that rate: x{1 + g:.2f}")
