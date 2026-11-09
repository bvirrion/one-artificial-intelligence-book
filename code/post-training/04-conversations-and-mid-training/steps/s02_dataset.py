from collections import Counter

from lab.chat import load_tokenizer
from lab.conversations import make_conversations, render

tok = load_tokenizer()
convs = make_conversations(tok, 3000, seed=101, turns=[1, 2, 3])
kinds = Counter(c.kind or c.rule or "plain" for c in convs)
turns = Counter(len(c.turns) for c in convs)
lengths = [len(render(tok, c)[0]) for c in convs]
trained = sum(sum(render(tok, c)[1]) for c in convs)
print("kinds:", dict(kinds))
print("turns:", dict(sorted(turns.items())))
print(f"tokens per conversation: {min(lengths)} to {max(lengths)}, mean "
      f"{sum(lengths) / len(lengths):.1f}")
print(f"trained tokens: {trained / sum(lengths):.2f} of all")
recall = next(c for c in convs if c.kind == "recall" and len(c.turns) == 3)
for m in recall.messages():
    print(f"  {m['role']:<9} {m['content']}")
