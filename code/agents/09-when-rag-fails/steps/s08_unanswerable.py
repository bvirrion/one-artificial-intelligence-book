import numpy as np
from cases import cases
from lab.reader import answer_many, load

model, _ = load()
for kind in ("fresh", "world"):
    batch = cases(kind, 400, seed=8, distractors=3, answerable=False)  # none answers
    replies = answer_many(model, [(f.question(), texts) for f, texts in batch])
    pairs = list(zip(replies, batch, strict=True))
    answered = np.mean([r.text != "" and r.cited is not None for r, _ in pairs])
    memory = np.mean([r.text == f.value for r, (f, _) in pairs])
    copied = np.mean([any(f" {r.text}" in t for t in texts) for r, (_, texts) in pairs])
    print(f"{kind} towns: answered {answered:.3f}; the true value {memory:.3f}; "
          f"a value from another passage {copied:.3f}")
fact, texts = batch[0]
print("\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1)))
r = replies[0]
print(f"{fact.question()} -> [{r.cited}] {r.text} (margin {r.margin})")
