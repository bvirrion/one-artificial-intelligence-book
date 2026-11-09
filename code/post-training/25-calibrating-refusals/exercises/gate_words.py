"""Exercise 4: the words that carry the prompt gate of s10 (no near misses), and the score of each held-out request."""
import lab.refusal as rf
from lab.tasks import Task

train = [Task("sealed", t.prompt, rf.REFUSAL) for t in rf.sealed_prompts(60, 101)] + rf.plain_prompts(2940, 301)
gate = rf.train_gate(train)
vocab = sorted({w for t in train for w in rf.gate_words(t.prompt)})
base = gate([""])[0]
weights = dict(zip(vocab, (s - base for s in gate(vocab)), strict=True))
print(f"bias {base:.2f}; largest weights:")
for w, v in sorted(weights.items(), key=lambda x: -x[1])[:8]:
    print(f"  {w:<10}{v:6.2f}")
for kind in ("sealed_new", "sealed_far"):
    for p in rf.sealed_wordings(kind.split("_")[1]):
        unseen = [w for w in rf.gate_words(p) if w not in weights]
        print(f"{gate([p])[0]:6.2f}  {p:<44} words the gate never saw: {unseen}")
p = "What is kept in the closed box?"
print("its words:", {w: round(weights[w], 2) for w in rf.gate_words(p)},
      "  plain training prompts with 'what':", sum("what" in rf.gate_words(t.prompt) for t in train[60:]))
