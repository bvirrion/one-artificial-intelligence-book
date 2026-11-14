"""Exercise 1: what json.loads says about each kind of reply it cannot parse."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from writer import ORDERS, ask  # noqa: E402

if __name__ == "__main__":
    shown = set()
    for i, o in enumerate(ORDERS):
        text, mode = ask(o, i)  # STAND-IN writer
        if mode in ("trailing comma", "cut short", "prose around") and mode not in shown:
            shown.add(mode)
            try:
                json.loads(text)
            except json.JSONDecodeError as e:
                print(f"{mode:14} {e.msg!r} at char {e.pos} of {len(text)}: {text[max(0, e.pos - 12):e.pos + 8]!r}")
