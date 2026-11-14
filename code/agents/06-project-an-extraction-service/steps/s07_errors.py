import json
import random
import re
from unittest import mock

import docs
from docs import FIELDS, NEW_FAMILIES, label, render, splits
from extractor import fits
from lab.harness import RAW, Item, Suite, json_fields
from patterns import regex_extract
from service import loaded, serve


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


def unscanned(record):
    with mock.patch.object(docs, "OCR", 0.0):  # the scanner misreads nothing
        return render(record, "table", random.Random(0))


def noises(text, record, family):
    """The kinds of mess in a document; the generator knows them, a real archive would not."""
    day = int(record["date"][8:])
    kinds = [k for k, has in (
        ("too long", not fits(text)),
        ("misread", family == "table" and text != unscanned(record)),
        ("slash date up to day 12", family in ("email", "invoice") and day <= 12),
        ("new family", family in NEW_FAMILIES)) if has]
    return kinds or ["none"]


def same_day(a, b):
    """A lenient date grader: the same year, and the same two numbers for day and month."""
    return a and b and a[:4] == b[:4] and sorted(a[5:].split("-")) == sorted(b[5:].split("-"))


train, dev, test = splits()
shipped = Service(loaded(new_docs=600)[0], rounds=0, name="shipped")  # C1 and C3
texts = [t for t, _, _ in test]
records = [json.loads(r) for r in shipped.respond(texts, None)]
print(f"{'kind of mess':28}{'documents':>10}{'fields wrong':>14}")
for kind in ("none", "misread", "slash date up to day 12", "new family", "too long"):
    rows = [(rec, r) for rec, (t, r, f) in zip(records, test, strict=True)
            if kind in noises(t, r, f)]
    wrong = sum(rec.get(f) != r[f] for rec, r in rows for f in FIELDS) / (8 * len(rows))
    print(f"{kind:28}{len(rows):10d}{wrong:14.3f}")
slashed = [i for i, (_, _, f) in enumerate(test) if f in ("email", "invoice")]
readers = {"regex": [regex_extract(t) for t in texts], "shipped": records,
           "shipped with C2": [month_first(t, r) if "date" in r else r
                               for t, r in zip(texts, records, strict=True)]}
print(f"dates of {len(slashed)} e-mails and invoices{'strict':>12}{'lenient':>10}")
for name, read in readers.items():
    strict = sum(read[i].get("date") == test[i][1]["date"] for i in slashed) / len(slashed)
    lenient = sum(bool(same_day(read[i].get("date"), test[i][1]["date"]))
                  for i in slashed) / len(slashed)
    print(f"{name:40}{strict:10.3f}{lenient:10.3f}")
r = label(random.Random(3))  # one string, two days: as an e-mail and an invoice write them
pair = [(f, render({**r, "date": d}, f, random.Random(0)), d)
        for f, d in (("email", "2026-04-03"), ("invoice", "2026-03-04"))]
for (family, text, day), rec in zip(pair, shipped.respond([t for _, t, _ in pair], None),
                                    strict=True):
    rec, written = json.loads(rec), re.search(r"\d\d/\d\d/\d{4}", text)[0]
    c2 = month_first(text, rec)["date"]
    print(f"{family:8}{written:12}label {day}  shipped {rec['date']}  C2 {c2}"
          f"  lenient {bool(same_day(c2, day))}")
