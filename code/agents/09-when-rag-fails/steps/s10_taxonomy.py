import random

from cases import cases, changed, cites
from lab.evalstats import mean_ci
from lab.reader import answer_many, load

model, _ = load()
rng = random.Random(10)


def replies(batch):
    return answer_many(model, [(f.question(), texts) for f, texts in batch])


def wrong(batch):
    """Per case: does READER's answer differ from the fact's value?"""
    return [r.text != f.value for r, (f, _) in zip(replies(batch), batch, strict=True)]


def swap(f, texts):  # the right passage now says something else
    new = changed(f, rng)
    return new, [new.passage() if t == f.passage() else t for t in texts]


failures = {"ignored among 7 others": wrong(cases("fresh", 300, 11, distractors=7))}
conflict = [swap(f, t) for f, t in cases("world", 300, 12)]
failures["conflict: passage not followed"] = wrong(conflict)
stale = [(changed(f, rng), t) for f, t in cases("world", 300, 15)]  # index not updated
failures["stale: not today's answer"] = wrong(stale)
batch = cases("fresh", 300, 13, distractors=5)
failures["right, cited wrongly"] = [not cites(r, t, f.passage()) for r, (f, t) in
                                    zip(replies(batch), batch, strict=True)
                                    if r.text == f.value]
batch = cases("fresh", 300, 14, distractors=3, answerable=False)
failures["unanswerable, answered"] = [r.cited is not None for r in replies(batch)]
for name, flags in failures.items():
    iv = mean_ci([float(x) for x in flags], method="wilson")
    print(f"{name:30} {len(flags):3} cases  rate {iv}")
