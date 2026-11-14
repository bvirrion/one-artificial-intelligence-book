"""The share of the catalogue's questions answered right by the three methods: before the
change, after it with nothing updated, and after the update; from the models of s09_table.py:
accuracy.csv."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/agents" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from catalogue import CATALOGUE, index, month, pack  # noqa: E402
from lab.reader import answer_many, passages  # noqa: E402
from lab.reader import load as load_reader  # noqa: E402
from tune import load  # noqa: E402

catalogue = {0: CATALOGUE, 1: month(CATALOGUE)}
reader, tuned = load_reader()[0], {m: load(month=m)[0] for m in catalogue}


def right(method, known, truth):
    facts = catalogue[truth]
    if method == "prompt":
        model, items = reader, [(f.question(), pack(f.question(), passages(catalogue[known])))
                                for f in facts]
    elif method == "retrieve":
        store = index(catalogue[known])
        model, items = reader, [(f.question(), [c.text for c in store.search(
            f.question(), 2, mode="lexical")]) for f in facts]
    else:
        model, items = tuned[known], [(f.question(), []) for f in facts]
    replies = answer_many(model, items)
    return sum(r.text == f.value for r, f in zip(replies, facts, strict=True)) / len(facts)


OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "accuracy.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "method", "before", "stale", "updated"])
    for x, method in enumerate(("prompt", "retrieve", "fine-tune")):
        w.writerow([x, method] + [f"{right(method, k, t):.4f}" for k, t in ((0, 0), (0, 1),
                                                                             (1, 1))])
