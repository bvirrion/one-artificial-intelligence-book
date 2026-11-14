"""Exercise 4: TUNED trained with half its catalogue questions reworded: right with no
passage, as asked and reworded, against TUNED as trained in the chapter."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import CATALOGUE, reworded  # noqa: E402
from lab.reader import answer_many  # noqa: E402
from tune import load  # noqa: E402

for share in (0.0, 0.5):
    model, report = load(reworded=share)
    row = []
    for ask in (lambda f: f.question(), reworded):
        replies = answer_many(model, [(ask(f), []) for f in CATALOGUE])
        row.append(sum(r.text == f.value
                       for r, f in zip(replies, CATALOGUE, strict=True)) / 400)
    print(f"reworded in training {share:.1f}: as asked {row[0]:.3f}, reworded {row[1]:.3f},"
          f" loss {report['curve'][-1]:.3f}")
