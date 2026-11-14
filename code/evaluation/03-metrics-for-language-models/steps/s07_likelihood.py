from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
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
picked = [max(range(3), key=lambda j: total[3 * i + j]) for i in range(len(tasks))]
print(f"multiple choice by total log-probability: {sum(p == 0 for p in picked) / 600:.3f}")
gen = run(Suite.from_tasks("plural", tasks), LabModel(model, tok, "B")).score()["all"]
print(f"generation, exact match:                  {gen.estimate:.3f}")
