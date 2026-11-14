import json
import re

from docs import FIELDS, NEW_FAMILIES, TRAIN_FAMILIES, documents
from lab.harness import RAW, Item, Suite, json_fields, run
from service import loaded, serve

MARGIN = 0.01  # the largest loss in field-level accuracy a change may cost


class Service:
    """The service as a model for Book 11's harness: a document in, its record out as JSON."""

    def __init__(self, model, rounds=3, name="service", dates=None):
        self.model, self.rounds, self.name, self.id = model, rounds, name, None
        self.dates = dates  # an optional rule that reads the date from the text

    def respond(self, requests, decoding, seed=0):
        out = serve(self.model, requests, self.rounds)
        if self.dates:
            out = [(self.dates(text, rec) if rec else rec, s, a)
                   for text, (rec, s, a) in zip(requests, out, strict=True)]
        return [json.dumps(record or {"status": status}) for record, status, _ in out]


def suite(name, docs, fields=FIELDS):
    """One item per document; the grader gives the share of the fields that are right."""
    items = [Item(f"{name}-{i:03d}", text, record,
                  {"family": family, "group": "new" if family in NEW_FAMILIES else "seen"})
             for i, (text, record, family) in enumerate(docs)]
    return Suite(name, items, json_fields(list(fields)), format=RAW)


def month_first(text, record):
    """The proposed rule: a date written aa/bb/yyyy is month aa, day bb."""
    m = re.search(r"(\d\d)/(\d\d)/(\d{4})", text)
    return {**record, "date": f"{m[3]}-{m[1]}-{m[2]}"} if m else record


CHANGES = {"C1": "train on 600 invoices and chats as well",
           "C2": "read slash dates month first", "C3": "drop the repair"}


def propose(change, current):
    """The current service with one change made."""
    model, rounds, dates = current.model, current.rounds, current.dates
    if change == "C1":
        model = loaded(new_docs=600)[0]  # a second cached run: invoices and chats added
    elif change == "C2":
        dates = month_first
    else:
        rounds = 0
    return Service(model, rounds, change, dates)


gate_set = suite("shipping-gate", documents(300, TRAIN_FAMILIES + NEW_FAMILIES, "gate"))
current, shipped = Service(loaded()[0], name="current"), []
before = run(gate_set, current)
for change, what in CHANGES.items():
    proposed = propose(change, current)
    after = run(gate_set, proposed)
    diff = before.compare(after)
    accepted = diff.interval.low >= -MARGIN
    print(f"{change}, {what}: {'accepted' if accepted else 'rejected'}\n  {diff.line()}")
    if accepted:
        current, before, shipped = proposed, after, shipped + [change]
print(f"shipped: {' and '.join(shipped)}, field-level accuracy {before.score()['all'].fmt()}")
