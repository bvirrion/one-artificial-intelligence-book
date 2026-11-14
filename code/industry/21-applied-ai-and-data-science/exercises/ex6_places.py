"""Exercise 6: who states ranges where, firm by firm."""
from common import step

s = step("s05_places.py")
places = s["places"]
PLACES = ["California, New York or Washington", "elsewhere in the US", "abroad"]
print(f"{'firm':10}" + "".join(f"{p[:20]:>24}" for p in PLACES))
for f in ("Anthropic", "OpenAI", "xAI", "Cohere", "Scale AI"):
    cells = []
    for p in PLACES:
        y, n = places[f, p, "yes"], places[f, p, "no"]
        cells.append(f"{y:4} of {y + n:4} ({y / (y + n):4.0%})" if y + n else "-")
    print(f"{f:10}" + "".join(f"{c:>24}" for c in cells))
