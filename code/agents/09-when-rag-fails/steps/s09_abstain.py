import numpy as np
from cases import cases
from lab.reader import answer_many, load

model, _ = load()
batch = cases("fresh", 400, seed=9, distractors=3) + \
    cases("fresh", 400, seed=90, distractors=3, answerable=False)
replies = answer_many(model, [(right.question(), texts) for right, texts in batch])
margin = np.array([r.margin for r in replies])
right = np.array([k < 400 and r.text == f.value for k, (r, (f, _)) in
                  enumerate(zip(replies, batch, strict=True))])
print("threshold  answered  right when answered  unanswerable answered")
for t in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
    keep = margin >= t  # below the threshold READER says: not in the sources
    print(f"{t:9.1f}  {keep.mean():8.3f}  {right[keep].mean():19.3f}  "
          f"{keep[400:].mean():21.3f}")
