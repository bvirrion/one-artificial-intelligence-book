from lab.assistant import assistant
from lab.sft import reply_logp
from lab.tasks import make_tasks, plural

model, tok = assistant("base")
tasks = make_tasks(600, seed=8, families=["plural"])
options = []  # the right plural, the word itself, and a wrong ending
for t in tasks:
    word = t.prompt.split()[-1]
    wrong = word + "s" if plural(word) != word + "s" else word + "es"
    options.append([t.answer, word, wrong])
pairs = [(t.prompt, o) for t, opts in zip(tasks, options, strict=True) for o in opts]
mean = reply_logp(model, tok, pairs)  # mean log-probability per token, stop included
total = [m * (len(tok.encode(r)) + 1) for m, (_, r) in zip(mean, pairs, strict=True)]
rules = {"total": total, "per token": mean,
         "per character": [s / len(r) for s, (_, r) in zip(total, pairs, strict=True)]}
picks = {}
for name, s in rules.items():
    picks[name] = [max(range(3), key=lambda j: s[3 * i + j]) for i in range(len(tasks))]
    share = [sum(p == j for p in picks[name]) / 600 for j in range(3)]
    print(f"{name:<14} right {share[0]:.3f}  the word {share[1]:.3f}  "
          f"wrong ending {share[2]:.3f}")
flips = sum(a != b for a, b in zip(picks["total"], picks["per token"], strict=True))
print(f"items where total and per-token pick differently: {flips} of 600")
