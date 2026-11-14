from itertools import permutations

from lab.assistant import assistant
from lab.evalstats import paired_diff
from lab.harness import Decoding, LabModel, Suite, few_shot, run
from lab.tasks import make_tasks

model = LabModel(*assistant("base"), "assistant-base")  # ASSISTANT, batched
tasks = make_tasks(480, seed=11, words="new")  # Book 9's suite, on held-out words
suite = Suite.from_tasks("suite", tasks, decoding=Decoding(max_new=8))
shots = [(e.prompt, e.answer) for e in make_tasks(3, seed=99, words="new")]
for prompt, answer in shots:
    print(f"example: {prompt!r} -> {answer!r}")

scores = {}
for order in permutations(range(3)):
    results = run(suite.replace(format=few_shot([shots[i] for i in order])), model)
    scores[order] = [r["score"] for r in results.records]
    print(order, results.score()["all"])
best = max(scores, key=lambda o: sum(scores[o]))
worst = min(scores, key=lambda o: sum(scores[o]))
print(f"best {best} - worst {worst}:", paired_diff(scores[best], scores[worst]).interval)
