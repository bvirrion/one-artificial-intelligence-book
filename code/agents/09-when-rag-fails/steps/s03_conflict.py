import random
from collections import Counter

from cases import cases, changed
from lab.reader import answer_many, load

model, _ = load()
rng, batch = random.Random(3), []
for right, texts in cases("world", 400, seed=3, distractors=2):
    new = changed(right, rng)  # the passage now says what READER never saw
    texts = [new.passage() if t == right.passage() else t for t in texts]
    batch.append((right, new, texts))
replies = answer_many(model, [(right.question(), t) for right, _, t in batch])
pairs = list(zip(replies, batch, strict=True))
said = Counter("passage" if r.text == new.value else
               "memory" if r.text == right.value else "other"
               for r, (right, new, _) in pairs)
print("400 world facts, passage changed:",
      {k: said[k] for k in ("passage", "memory", "other")})
ratio = said["memory"] / (said["memory"] + said["passage"])
print(f"memorization ratio: {ratio:.3f}")
k = next(k for k, (r, (right, _, _)) in enumerate(pairs) if r.text == right.value)
(r, (right, new, _)) = pairs[k]
print(f"passage: {new.passage()}\n{right.question()} -> [{r.cited}] {r.text}"
      f" (trained on: {right.value})")
