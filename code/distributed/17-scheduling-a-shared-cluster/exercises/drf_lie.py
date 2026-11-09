"""Exercise 5: A's lie of a task as large as the machine, with A first and then B first when shares are equal."""
from lab.schedsim import drf

CAP = (9, 18)
for first in ("A", "B"):
    names = {"A": first == "A" and "1A" or "2A", "B": first == "B" and "1B" or "2B"}  # drf breaks ties by name
    lie = {names["A"]: (9, 18), names["B"]: (3, 1)}
    got = drf(CAP, lie)
    print(f"{first} first on ties: A gets {got[names['A']]} task of (9, 18), so {4 * got[names['A']]} real tasks; "
          f"B gets {got[names['B']]}")
