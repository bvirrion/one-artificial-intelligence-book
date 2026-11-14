"""Exercise 4: the week again, with the fixes added one at a time: manifests read a line at a
time, pounds converted, and EXTRACTOR retrained with invoices and chats; the straight-through
rate by kind and the agreed criteria met."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from criteria import judge  # noqa: E402
from customer import MIX, week  # noqa: E402
from fixed import grade  # noqa: E402

runs = {"chapter 6": {"split": False, "pounds": False}, "+ lines": {"pounds": False},
        "+ pounds": {}, "+ retrained": {"new_docs": 600}}
docs, table = week(), {}
for label, fixes in runs.items():
    table[label] = grade(docs, **fixes)
print(f"{'kind':9}" + "".join(f"{label:>13}" for label in runs))
for kind in ("all",) + tuple(MIX):
    cells = []
    for graded in table.values():
        rows = [g[1] for g in graded if kind == "all" or g[0] == kind]
        cells.append(f"{sum(rows) / len(rows):13.3f}")
    print(f"{kind:9}" + "".join(cells))
for label, graded in table.items():
    rows = judge(graded)
    print(f"{label:12}: " + ", ".join(f"{w} {sum(r[4] == w for r in rows)}"
                                      for w in ("met", "open", "missed")))
