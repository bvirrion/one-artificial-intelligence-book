import numpy as np
from cases import cases, cites
from lab.reader import answer_many, load

model, _ = load()
for kind in ("fresh", "world"):
    batch = cases(kind, 400, seed=2, distractors=2)  # the right passage and two others
    replies = answer_many(model, [(right.question(), texts) for right, texts in batch])
    pairs = list(zip(replies, batch, strict=True))
    text = np.mean([r.text == right.value for r, (right, _) in pairs])
    cited = np.mean([cites(r, texts, right.passage()) for r, (right, texts) in pairs])
    print(f"{kind} towns: answer right {text:.3f}, right passage cited {cited:.3f}")
