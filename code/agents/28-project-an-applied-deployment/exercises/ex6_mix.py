"""Exercise 6: a promotion brings twice the share of messages that are neither a status nor a
help question; the same system, judged on a week of the new mix."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from client import message  # noqa: E402
from criteria import evaluate, judge  # noqa: E402

for other in (0.20, 0.40):
    mix = {"status": 0.55 * (1 - other) / 0.80, "faq": 0.25 * (1 - other) / 0.80,
           "other": other}
    rows = judge(evaluate([message(i, "promotion", mix=mix) for i in range(2000)], 2))
    print(f"other messages {other:.2f}:")
    for name, _, _, n, iv, word in rows:
        print(f"  {name:13} n {n:4}  {iv.fmt():22} {word}")
