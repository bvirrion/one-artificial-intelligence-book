import hashlib
import json

from lab.harness import run
from variants import SUITE, model

b = model("B")
first, second = (run(SUITE, b, cache=False) for _ in range(2))
fields = {}
for x, y in zip(first.records, second.records, strict=True):
    for f in x:
        if x[f] != y[f]:
            fields[f] = fields.get(f, 0) + 1
print("records:", len(first.records), " fields that differ:", fields)


def digest(res, drop=()):
    lines = [json.dumps({k: v for k, v in r.items() if k not in drop}, sort_keys=True)
             for r in res.records]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]


print("whole records equal:", digest(first) == digest(second))
print("without 'seconds':  ", digest(first, {"seconds"}), digest(second, {"seconds"}))
print("configs equal:", first.config == second.config)
