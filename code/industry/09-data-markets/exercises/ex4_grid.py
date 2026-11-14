"""Exercise 4: the labelling project's cost per item across minutes per rating and raters per item,
at the middle of the hourly range."""
from common import step

s = step("s04_labels.py")
print("minutes " + "".join(f"{k:>8} raters" for k in (1, 3, 5)))
for minutes in (1, 2, 4):
    row = [s["cost"](s["ITEMS"], k, 40.0, minutes=minutes)[1] / s["ITEMS"] for k in (1, 3, 5)]
    print(f"{minutes:7} " + "".join(f"{c:15.2f}" for c in row))
