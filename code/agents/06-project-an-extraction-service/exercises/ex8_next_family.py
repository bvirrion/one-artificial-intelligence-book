"""Exercise 8: a seventh family, written here and seen by no one before: a manifest line."""
import json
import random

from _load import load
from docs import FIELDS, label
from patterns import regex_extract

S08 = load("s08_report.py")
service = S08["service"]


def manifest(r, rng):
    return (f"MANIFEST {rng.randint(1, 99):02d} / ref {r['shipment']} / {r['origin']} to "
            f"{r['destination']} / {r['date']} / {r['pieces']} parcels, {r['weight']} kilos / "
            f"{r['carrier']}, {r['service']}")


docs = []
for i in range(200):
    rng = random.Random(f"manifest:{i}")
    r = label(rng)
    docs.append((manifest(r, rng), r))
print(docs[0][0])
replies = [json.loads(x) for x in service.respond([t for t, _ in docs], None)]
returned = [(x, r) for x, (_, r) in zip(replies, docs, strict=True) if "status" not in x]
for name, preds in (("regex", [regex_extract(t) for t, _ in docs]), ("shipped", replies)):
    right = {f: sum(p.get(f) == r[f] for p, (_, r) in zip(preds, docs, strict=True)) / len(docs)
             for f in FIELDS}
    print(f"{name:8} " + " ".join(f"{f[:5]} {v:.2f}" for f, v in right.items()))
silent = sum(any(x[f] != r[f] for f in FIELDS) for x, r in returned)
print(f"shipped: {len(returned)} of {len(docs)} returned, {silent} of them with a wrong field")
