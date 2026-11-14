"""Exercise 8: for each mutant the grader pays in full, a call on which it differs from the
right code, if one of a few hundred candidate calls finds it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from fuzz import every_mutant  # noqa: E402
from lab.toyrepo import clean_sources  # noqa: E402

PAID = {"pricing.py:13:12", "pricing.py:13:14", "pricing.py:13:25", "pricing.py:13:28",
        "pricing.py:28:44", "pricing.py:31:37", "inventory.py:6:28", "inventory.py:19:32",
        "dates.py:3:53", "dates.py:12:16", "dates.py:19:12", "dates.py:19:14",
        "dates.py:19:23", "dates.py:19:26", "dates.py:19:36", "dates.py:19:38",
        "dates.py:28:36", "dates.py:28:47", "stats.py:16:26", "stats.py:16:31"}
CALLS = {
    "pricing.py": [f"apply_discount(1000, {p})" for p in (-1, 0, 100, 101)]
    + [f"add_tax({c}, {r})" for c in range(1, 100) for r in (1, 7, 49)]
    + ["shipping(5000)"],
    "inventory.py": ['reserve({}, "lid", 1)', 'low_stock({"mug": 5})'],
    "dates.py": [f'parse_date("2026-{m:02d}-{d:02d}")'
                 for m in (0, 1, 12, 13) for d in (1, 31, 32)]
    + ['parse_date("2024-02-30")']
    + [f"weekday(({y}, 1, 1))" for y in range(1890, 2031)],
    "stats.py": ["median([1, 2, 3])", "median([3])"],
}


def outcome(code, call):
    scope = {}
    exec(code, scope)
    try:
        return repr(eval(call, scope))
    except Exception as e:  # noqa: BLE001  a refusal is an outcome too
        return type(e).__name__


clean = clean_sources()
for at, change, _, text in every_mutant():
    if at in PAID:
        name = at.split(":")[0]
        hit = next((c for c in CALLS[name]
                    if outcome(clean["shop/" + name], c) != outcome(text, c)), None)
        found = f"{hit}: {outcome(clean['shop/' + name], hit)} -> {outcome(text, hit)}"
        print(f"{at:<19}{change:<13}{found if hit else 'no witness found'}")
