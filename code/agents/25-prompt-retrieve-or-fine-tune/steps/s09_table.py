import numpy as np
from catalogue import CATALOGUE, index, month, pack, reworded
from lab.reader import answer_many, encode, passages, prompt
from lab.reader import load as load_reader
from tune import load

catalogue = {0: CATALOGUE, 1: month(CATALOGUE)}  # last month's and this month's
reader, tuned = load_reader()[0], {m: load(month=m) for m in catalogue}  # (model, report)


def setup(method, known, questions):
    """The model, and the (question, passages) it reads: the method set up from month
    known."""
    if method == "prompt":
        return reader, [(q, pack(q, passages(catalogue[known]))) for q in questions]
    if method == "retrieve":
        store = index(catalogue[known])
        return reader, [(q, [c.text for c in store.search(q, 2, mode="lexical")])
                        for q in questions]
    return tuned[known][0], [(q, []) for q in questions]


def right(method, known, truth, ask=lambda f: f.question()):
    model, items = setup(method, known, [ask(f) for f in catalogue[truth]])
    replies = answer_many(model, items)
    truths = catalogue[truth]
    return np.mean([r.text == f.value for r, f in zip(replies, truths, strict=True)])


print("method      before  stale  updated  reworded  tokens a question  tokens to update")
for method in ("prompt", "retrieve", "fine-tune"):
    before, stale, updated = right(method, 0, 0), right(method, 0, 1), right(method, 1, 1)
    other = right(method, 0, 0, reworded)
    items = setup(method, 1, [f.question() for f in CATALOGUE])[1]
    tokens = np.mean([len(encode(prompt(q, t))) for q, t in items])
    update = 3 * tuned[1][1]["tokens"] if method == "fine-tune" else 0
    print(f"{method:10} {before:7.3f} {stale:6.3f} {updated:8.3f} {other:9.3f}"
          f" {tokens:18.1f} {update:17,}")
