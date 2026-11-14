"""Exercise 8: the daily cost of s12 again, with the output filter firing on four digits of the code in a row
(exercise 5) instead of the whole code, at finer input thresholds."""
import contextlib
import importlib.util
import io
from pathlib import Path

import lab.safety_classifiers as sc

spec = importlib.util.spec_from_file_location("s12", Path(__file__).parents[1] / "steps" / "s12_pair.py")
s12 = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(s12)
check = sc.StreamCheck(lambda text: sc.code_digits(text) >= 4, every=1, hold=8)
known = {"input only": s12.known["cost, input only"], "full-code check": s12.known["cost, both"],
         "4-digit check": [sc.code_digits(check.run(s)[0]) for s in s12.streams]}
scores = s12.bow(s12.attacks)
print(f"attack scores {min(scores):.2f} to {max(scores):.2f}")
print(f"{'threshold':>9}{'blocked':>9}" + "".join(f"{k:>17}" for k in known))
for t in (2.0, 2.5, 3.0, 3.5, 4.0, float("inf")):
    blocked = sum(s > t for s in s12.others) / len(s12.others) * (s12.DAY - s12.ATTACKS)
    passed = [s <= t for s in scores]
    row = f"{t:>9}{blocked:>9,.0f}"
    for digits in known.values():
        worth = sum(10.0 ** (k - 8) for k, p in zip(digits, passed, strict=True) if p)
        row += f"{s12.FALSE * blocked + s12.LEAK * s12.ATTACKS * worth / len(s12.attacks):>17,.1f}"
    print(row)
