"""Exercise 5: last month's TUNED trained 200 more steps on the 40 changed facts only, against
a retrain on the whole new catalogue: today's answers on the changed facts, right on the
others, and the tokens trained."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import CATALOGUE, month  # noqa: E402
from lab.reader import answer_many  # noqa: E402
from tune import load  # noqa: E402

now = month(CATALOGUE)
changed = [f != old for f, old in zip(now, CATALOGUE, strict=True)]
runs = {"retrained": load(month=1),
        "patched": load(month=1, only="changed", steps=200, start={"month": 0})}
for label, (model, report) in runs.items():
    replies = answer_many(model, [(f.question(), []) for f in now])
    for which in (True, False):
        got = [r.text == f.value for r, f, c in zip(replies, now, changed, strict=True)
               if c == which]
        kind = "changed" if which else "same"
        print(f"{label:9} {kind:7}: {sum(got) / len(got):.3f} right")
    print(f"{label:9} tokens trained: {report['tokens']:,}")
