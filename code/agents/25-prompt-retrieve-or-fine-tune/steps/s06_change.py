import numpy as np
from catalogue import CATALOGUE, index, month
from lab.reader import answer_many
from lab.reader import load as load_reader
from tune import load

now = month(CATALOGUE)  # a month later: a tenth of the facts have new values
changed = {k for k, (f, old) in enumerate(zip(now, CATALOGUE, strict=True)) if f != old}
print(f"{len(changed)} of {len(CATALOGUE)} facts changed")
tuned, _ = load()  # trained on last month's catalogue
reader, _ = load_reader()


def retrieved(store):
    return [(f.question(), [c.text for c in store.search(f.question(), 2, mode="lexical")])
            for f in now]


runs = {"TUNED, no passage": (tuned, [(f.question(), []) for f in now]),
        "READER, last month's index": (reader, retrieved(index(CATALOGUE))),
        "READER, re-indexed": (reader, retrieved(index(now)))}
for label, (model, items) in runs.items():
    replies = answer_many(model, items)
    for which in ("changed", "same"):
        ks = [k for k in range(len(now)) if (k in changed) == (which == "changed")]
        today = np.mean([replies[k].text == now[k].value for k in ks])
        before = np.mean([replies[k].text == CATALOGUE[k].value for k in ks])
        margin = np.median([replies[k].margin for k in ks])
        print(f"{label:26} {which:7}: today's {today:.3f}, last month's {before:.3f},"
              f" median margin {margin:.2f}")
