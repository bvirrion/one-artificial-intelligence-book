"""Exercise 5: likelihood scoring with a long distractor: the right plural against the word written twice."""
from lab.assistant import assistant
from lab.sft import reply_logp
from lab.tasks import make_tasks

model, tok = assistant("base")
tasks = make_tasks(600, seed=8, families=["plural"])
pairs = []
for t in tasks:
    word = t.prompt.split()[-1]
    pairs += [(t.prompt, t.answer), (t.prompt, word), (t.prompt, f"{t.answer} {t.answer}")]
mean = reply_logp(model, tok, pairs)
size = [len(tok.encode(r)) + 1 for _, r in pairs]
total = [m * n for m, n in zip(mean, size, strict=True)]
for name, s in (("total", total), ("per token", mean)):
    picks = [max(range(3), key=lambda j: s[3 * i + j]) for i in range(600)]
    print(f"{name:<10} right {picks.count(0) / 600:.3f}  the word {picks.count(1) / 600:.3f}  "
          f"the plural twice {picks.count(2) / 600:.3f}")
print(f"tokens per option: right {sum(size[0::3]) / 600:.2f}  word {sum(size[1::3]) / 600:.2f}  "
      f"twice {sum(size[2::3]) / 600:.2f}")
