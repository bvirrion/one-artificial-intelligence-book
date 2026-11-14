"""Exercise 8: TUNED trained with no reading practice in its batches, against TUNED as in the
chapter: right with no passage, right reading four passages of 200 new towns, and which
value it gives on the changed facts when shown this month's passages."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import CATALOGUE, index, month  # noqa: E402
from lab.reader import answer_many, name, town  # noqa: E402
from tune import load  # noqa: E402

rng = random.Random(11)  # the towns of s05_finetune.py
fresh = [town(rng, name(rng, 3)) for _ in range(200)]
asked = [rng.choice(facts) for facts in fresh]
reading = [(f.question(), [g.passage() for g in facts])
           for f, facts in zip(asked, fresh, strict=True)]
now = month(CATALOGUE)
changed = [k for k in range(400) if now[k] != CATALOGUE[k]]
store = index(now)
questions = [now[k].question() for k in changed]
shown = [(q, [c.text for c in store.search(q, 2, mode="lexical")]) for q in questions]
for read in (0.3, 0.0):
    model, _ = load(read=read)
    alone = answer_many(model, [(f.question(), []) for f in CATALOGUE])
    known = sum(r.text == f.value for r, f in zip(alone, CATALOGUE, strict=True)) / 400
    got = answer_many(model, reading)
    reads = sum(r.text == f.value for r, f in zip(got, asked, strict=True)) / 200
    said = answer_many(model, shown)
    today = sum(r.text == now[k].value for r, k in zip(said, changed, strict=True))
    old = sum(r.text == CATALOGUE[k].value for r, k in zip(said, changed, strict=True))
    print(f"reading practice {read:.1f}: no passage {known:.3f}, reading {reads:.3f},"
          f" shown today's: today's {today}, last month's {old} of {len(changed)}")
