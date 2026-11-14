"""Exercise 2: the halving time of the winning error, fitted on 2010-2014 and on 2014-2017."""
from common import step

s = step("s05_fixed.py")
series = s["winners"](s["rows"])
for a, b in ((2010, 2014), (2014, 2017), (2010, 2017)):
    part = {y: e for y, e in series.items() if a <= y <= b}
    print(f"{a}-{b}: halves every {s['halving_time'](part):.2f} years")
