import json
from collections import Counter

from docs import FIELDS, NEW_FAMILIES, splits
from lab.harness import RAW, Item, Suite, json_fields, run
from service import loaded, serve


class Service:
    """The service as a model for Book 11's harness: a document in, its record out as JSON."""

    def __init__(self, model, rounds=3, name="service"):
        self.model, self.rounds, self.name, self.id = model, rounds, name, None

    def respond(self, requests, decoding, seed=0):
        out = serve(self.model, requests, self.rounds)
        return [json.dumps(record or {"status": status}) for record, status, _ in out]


def suite(name, docs, fields=FIELDS):
    """One item per document; the grader gives the share of the fields that are right."""
    items = [Item(f"{name}-{i:03d}", text, record,
                  {"family": family, "group": "new" if family in NEW_FAMILIES else "seen"})
             for i, (text, record, family) in enumerate(docs)]
    return Suite(name, items, json_fields(list(fields)), format=RAW)


TARGETS = {"dev": 0.95, "test seen": 0.95, "test new": 0.90}  # on the interval's lower end
train, dev, test = splits()
model, report = loaded(new_docs=600)  # the shipped model: C1, and no repair (C3)
service = Service(model, rounds=0, name="shipped")
print(f"service: EXTRACTOR {report['stem']}, {report['documents']} training documents, "
      "no repair")
scores = {"dev": run(suite("shipping-dev", dev), service).score()["all"]}
for group, iv in run(suite("shipping-test", test), service).score(by="group").items():
    scores[f"test {group}"] = iv
for name, target in TARGETS.items():
    iv = scores[name]
    verdict = "met" if iv.low >= target else "not shown"
    print(f"{name:10} {iv.fmt()}  n {iv.n:3d}  target {target:.2f}: {verdict}")
replies = [json.loads(r) for r in service.respond([t for t, _, _ in test], None)]
status = Counter(r.get("status", "returned") for r in replies)
print(f"test: {dict(status)}")
wrong = Counter((family, f) for r, (_, target, family) in zip(replies, test, strict=True)
                if "status" not in r for f in FIELDS if r[f] != target[f])
silent = sum("status" not in r and any(r[f] != t[f] for f in FIELDS)
             for r, (_, t, _) in zip(replies, test, strict=True))
print(f"returned with a wrong field: {silent} of {status['returned']}; the most wrong:")
for (family, field), n in wrong.most_common(5):
    print(f"  {family:8}{field:12}{n:3d}")
