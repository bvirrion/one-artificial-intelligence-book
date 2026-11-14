"""Exercise 3: the share of each year's labelled models with open weights, and of the
weights' terms, in Epoch AI's table."""
from collections import Counter

from common import step

s = step("s05_components.py")
for year in range(2018, 2027):
    rows = [r for r in s["rows"] if r["date"].startswith(str(year)) and r["accessibility"]]
    terms = Counter(s["short"](r["accessibility"]) for r in rows
                    if r["accessibility"].startswith("Open weights"))
    n_open = sum(terms.values())
    print(f"{year}: {n_open:3} of {len(rows):3} open ({100 * n_open / len(rows):4.1f}%)  "
          f"unrestricted {terms['unrestricted']:2}, restricted {terms['restricted use']:2}, "
          f"non-commercial {terms['non-commercial']:2}")
