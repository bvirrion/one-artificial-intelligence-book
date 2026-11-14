"""Exercise 5: answer every question with the best help page, without checking that it shares
one of the page's words, on the shadow pilot's week."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import system  # noqa: E402
from criteria import evaluate, judge  # noqa: E402
from traffic import week  # noqa: E402

shadow = [m[1:] for m in week(1)]
for checked in (True, False):
    if not checked:
        system.KEYS = {}  # no page has words to check: the policy answers with any page
    rows = judge(evaluate(shadow, 2))
    print(f"words checked: {checked!s:5}")
    for name, _, _, n, iv, word in rows:
        print(f"  {name:13} n {n:4}  {iv.fmt():22} {word}")
