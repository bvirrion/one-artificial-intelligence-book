"""Exercise 1: the offsets counted from the right origin, the entry into force, against the
dates Article 113 states."""
from common import step

s = step("s02_wrong_origin.py")
origin = s["stated"]["entry into force"]
for name, months in s["OFFSETS"].items():
    built = s["add_months"](origin, months)
    gap = (built - s["stated"][name]).days
    print(f"{months:2d} months after {origin}: {built}; stated {s['stated'][name]}; {gap:+d} day")
