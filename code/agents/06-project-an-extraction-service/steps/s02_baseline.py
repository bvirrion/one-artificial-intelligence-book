from docs import FIELDS, NEW_FAMILIES, splits
from patterns import regex_extract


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
seen = [d for d in test if d[2] not in NEW_FAMILIES]
new = [d for d in test if d[2] in NEW_FAMILIES]
print(f"regular expressions; test: {len(seen)} documents of seen families, {len(new)} of new")
table({"dev": (regex_extract, dev), "test seen": (regex_extract, seen),
       "test new": (regex_extract, new)})
