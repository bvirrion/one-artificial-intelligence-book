from collections import Counter

from docs import FIELDS, NEW_FAMILIES, splits
from service import loaded, serve


def field_accuracy(predict, docs):
    """For each field, the share of documents whose predicted value is right."""
    preds = [predict(text) for text, _, _ in docs]
    return {f: sum(p[f] == r[f] for p, (_, r, _) in zip(preds, docs, strict=True)) / len(docs)
            for f in FIELDS}


def table(columns):
    """One column per (predict, documents): each field's accuracy, and their mean."""
    scores = {name: field_accuracy(*column) for name, column in columns.items()}
    print(f"{'field':12}" + "".join(f"{name:>14}" for name in columns))
    for f in FIELDS + ("mean",):
        row = [sum(s.values()) / len(FIELDS) if f == "mean" else s[f]
               for s in scores.values()]
        print(f"{f:12}" + "".join(f"{v:14.3f}" for v in row))


train, dev, test = splits()
model, report = loaded()  # EXTRACTOR: a cached run
print(f"EXTRACTOR: {report['documents']} training documents, {report['steps']} steps, "
      f"{report['seconds']} s; loss {report['curve'][0]:.3f} to {report['curve'][-1]:.3f}")
seen = [d for d in test if d[2] not in NEW_FAMILIES]
new = [d for d in test if d[2] in NEW_FAMILIES]
served = {}
for name, docs in (("dev", dev), ("test", test)):
    out = serve(model, [t for t, _, _ in docs])  # window check, checks, repair
    for (text, _, _), (record, _, _) in zip(docs, out, strict=True):
        served[text] = record or dict.fromkeys(FIELDS)  # refused: no field is right
    print(name, dict(Counter(status for _, status, _ in out)))
table({"dev": (served.get, dev), "test seen": (served.get, seen),
       "test new": (served.get, new)})
