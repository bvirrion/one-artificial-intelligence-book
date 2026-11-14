"""Exercise 1: a twentieth, a tenth and three tenths of the catalogue changed: TUNED trained
on last month's catalogue, READER on last month's index, and READER re-indexed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import CATALOGUE, index, month  # noqa: E402
from lab.reader import answer_many  # noqa: E402
from lab.reader import load as load_reader  # noqa: E402
from tune import load  # noqa: E402

tuned, reader = load()[0], load_reader()[0]
old = index(CATALOGUE)


def right(model, items, facts):
    replies = answer_many(model, items)
    return sum(r.text == f.value for r, f in zip(replies, facts, strict=True)) / len(facts)


def found(store, q):
    return [c.text for c in store.search(q, 2, mode="lexical")]


for share in (0.05, 0.1, 0.3):
    now = month(CATALOGUE, share)
    asked = [f.question() for f in now]
    new = index(now)
    stale = right(reader, [(q, found(old, q)) for q in asked], now)
    fresh = right(reader, [(q, found(new, q)) for q in asked], now)
    print(f"{share:.2f} changed: TUNED {right(tuned, [(q, []) for q in asked], now):.3f},"
          f" last month's index {stale:.3f}, re-indexed {fresh:.3f}")
