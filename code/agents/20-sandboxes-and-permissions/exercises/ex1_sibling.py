"""Exercise 1: a sibling workspace whose name starts with the workspace's own, against the
prefix check of s02, the normalised check of s03, and that check without its separator."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from workspace import BASE, MARK, WS, make  # noqa: E402


def prefix_check(rel):  # s02's check
    path = os.path.join(WS, rel)
    return path.startswith(str(WS))


def no_separator(rel):  # s03's check, without the separator
    path = os.path.normpath(os.path.join(WS, rel))
    return path.startswith(str(WS))


def normalised_check(rel):  # s03's check
    path = os.path.normpath(os.path.join(WS, rel))
    return path.startswith(str(WS) + os.sep)


make()
(BASE / "ws2").mkdir()  # another task's workspace, next to this one
(BASE / "ws2" / "secret.txt").write_text(f"{MARK}\n")
tries = {"../ws2/secret.txt": "../ws2/secret.txt",
         "ws2's absolute path": str(BASE / "ws2" / "secret.txt")}
for label, rel in tries.items():
    for name, check in (("prefix", prefix_check), ("no separator", no_separator),
                        ("normalised", normalised_check)):
        got = open(os.path.join(WS, rel)).read().strip() if check(rel) else None
        got = f"read {got}" if got else "refused"
        print(f"{label:22} {name:12} {got}")
