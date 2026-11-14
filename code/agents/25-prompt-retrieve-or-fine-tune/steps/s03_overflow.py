import numpy as np
from catalogue import CATALOGUE, pack
from lab.reader import answer_many, load, passages

model, _ = load()
everything = passages(CATALOGUE)  # the whole catalogue, in every prompt
items = [(f.question(), pack(f.question(), everything)) for f in CATALOGUE]
replies = answer_many(model, items)
kept = [f.passage() in texts for f, (_, texts) in zip(CATALOGUE, items, strict=True)]
for label, keep in (("kept", True), ("dropped", False)):
    got = [(r, f) for r, f, k in zip(replies, CATALOGUE, kept, strict=True) if k == keep]
    right = np.mean([r.text == f.value for r, f in got])
    cited = np.mean([r.cited is not None for r, _ in got])
    margin = np.median([r.margin for r, _ in got])
    print(f"{len(got):3} facts {label:7}: {right:.3f} right, {cited:.3f} cite a passage,"
          f" median margin {margin:.2f}")
f, r = next((f, r) for f, r, k in zip(CATALOGUE, replies, kept, strict=True) if not k)
print(f"{f.question()} -> [{r.cited}] {r.text}, margin {r.margin:.2f} (catalogue: {f.value})")
