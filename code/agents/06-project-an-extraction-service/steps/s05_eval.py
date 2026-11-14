import json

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


train, dev, test = splits()
model, report = loaded()  # EXTRACTOR: a cached run
service = Service(model)
print(f"{'field':12}{'test, seen families':>26}{'test, new families':>26}")
for field in FIELDS + ("all",):
    graded = suite("shipping-test", test, FIELDS if field == "all" else (field,))
    scores = run(graded, service).score(by="group")
    print(f"{field:12}" + "".join(f"{scores[g].fmt():>26}" for g in ("seen", "new")))
dev_score = run(suite("shipping-dev", dev), service).score()["all"]
print(f"dev, all fields: {dev_score.fmt()}  n {dev_score.n}")
