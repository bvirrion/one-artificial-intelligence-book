from collections import Counter

from catalogue import CATALOGUE, index, month
from lab.reader import answer_many
from lab.reader import load as load_reader
from tune import load

now = month(CATALOGUE)
changed = [k for k, (f, old) in enumerate(zip(now, CATALOGUE, strict=True)) if f != old]
store = index(now)  # re-indexed: the passages are this month's
asked = [now[k].question() for k in changed]
items = [(q, [c.text for c in store.search(q, 2, mode="lexical")]) for q in asked]
models = {"READER": load_reader()[0], "TUNED, last month": load()[0],
          "TUNED, retrained": load(month=1)[0]}
for label, model in models.items():
    for given, batch in (("passages", items), ("no passage", [(q, []) for q, _ in items])):
        replies = answer_many(model, batch)
        said = Counter("today's" if r.text == now[k].value else
                       "last month's" if r.text == CATALOGUE[k].value else "other"
                       for r, k in zip(replies, changed, strict=True))
        counts = ", ".join(f"{key} {said[key]:2}"
                           for key in ("today's", "last month's", "other"))
        print(f"{label:17} {given:10}: {counts}")
