import numpy as np
from cases import cases, cites, supports
from lab.reader import answer_many, load

model, _ = load()
batch = cases("fresh", 400, seed=7, distractors=5)  # the right passage among six
replies = answer_many(model, [(f.question(), texts) for f, texts in batch])
right, cited, attributable = [], [], []
for r, (fact, texts) in zip(replies, batch, strict=True):
    shown = texts[r.cited - 1] if r.cited and 0 < r.cited <= len(texts) else ""
    right.append(r.text == fact.value)
    cited.append(cites(r, texts, fact.passage()))
    attributable.append(supports(shown, fact.question(), r.text))  # needs no gold
right, cited, attributable = map(np.array, (right, cited, attributable))
print(f"answer right {right.mean():.3f}; right answer, another passage cited: "
      f"{(right & ~cited).sum()}")
print(f"citation precision (the cited passage states the answer): "
      f"{attributable.mean():.3f}")
print(f"the check flags {(~attributable).sum()}: {(right & ~attributable).sum()} "
      f"right answers cited wrongly, {(~right & ~attributable).sum()} of the "
      f"{(~right).sum()} wrong answers")
k = int(np.flatnonzero(right & ~cited)[0])
fact, texts = batch[k]
print("\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1)))
print(f"{fact.question()} -> [{replies[k].cited}] {replies[k].text}")
