"""Exercise 3: a pattern without anchors, and a day that matches the pattern and does not exist."""
from datetime import date

from lab.tools import validate

if __name__ == "__main__":
    loose, anchored = {"pattern": r"\d{4}-\d{2}-\d{2}"}, {"pattern": r"^\d{4}-\d{2}-\d{2}$"}
    for text in ("2026-03-14", "shipped 2026-03-14, late", "2026-02-30", "2026-13-01"):
        try:
            real = date.fromisoformat(text).isoformat()
        except ValueError as e:
            real = f"not a day ({e})"
        print(f"{text!r:28} loose {not validate(text, loose)!s:5} anchored {not validate(text, anchored)!s:5}"
              f" {real}")
