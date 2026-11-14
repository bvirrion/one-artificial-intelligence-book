"""Exercise 4: what each round of repair buys, on the test set: records made valid, and how many
of their fields are right."""
from collections import Counter

from _load import load
from docs import FIELDS
from service import serve

S05 = load("s05_eval.py")
model, test = S05["model"], S05["test"]
texts = [t for t, _, _ in test]
for rounds in range(4):
    out = serve(model, texts, rounds)
    status = Counter(s for _, s, _ in out)
    fixed = [(rec, r) for (rec, s, _), (_, r, _) in zip(out, test, strict=True) if s == "repaired"]
    right = sum(rec[f] == r[f] for rec, r in fixed for f in FIELDS)
    share = right / (len(fixed) * len(FIELDS)) if fixed else float("nan")
    print(f"rounds {rounds}: {dict(status)}; repaired fields right {share:.3f}")
