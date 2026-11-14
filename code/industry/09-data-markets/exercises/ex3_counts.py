"""Exercise 3: what a table of announcements counts, by licensee and by whether a value is stated."""
from collections import Counter

from common import step

s = step("s01_deals.py")
print("by licensee:", dict(Counter(d["licensee"] for d in s["deals"])))
print("value stated:", dict(Counter(d["value"] is not None for d in s["deals"])))
print("by source:", dict(Counter(d["source_kind"] for d in s["deals"])))
