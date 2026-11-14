"""Exercise 4: one LaTeX macro per results value, written from the files, so that a draft
which prints \\res... macros instead of digits cannot go stale; the same macros after the
rerun of s06."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from evidence import flat  # noqa: E402


def name(key: str) -> str:
    """family/exact/share 90/0 -> \\resFamilyExactShareNineZeroZero: a macro name has
    letters only, so each digit is spelt."""
    words = "Zero One Two Three Four Five Six Seven Eight Nine".split()
    spelt = "".join(f" {words[int(c)]} " if c.isdigit() else c for c in key)
    return "\\res" + "".join(w.capitalize() for w in re.split(r"[^A-Za-z]+", spelt) if w)


def macros(values: dict, places: dict) -> list[str]:
    """A \\newcommand for each key in `places`, printing its value to that many decimals."""
    return [f"\\newcommand{{{name(k)}}}{{{values[k]:.{p}f}}}" for k, p in places.items()]


PLACES = {"family/exact/share": 2, "family/exact/share 90/0": 2, "family/exact/share 90/1": 2,
          "family/edit/share": 2, "family/exact/curve/48": 3}
values = flat()
lines = macros(values, PLACES)
print("\n".join(lines))
names = [name(k) for k, x in values.items() if isinstance(x, int | float)
         and not isinstance(x, bool)]
print(f"{len(names)} numeric values, {len(set(names))} distinct macro names")
