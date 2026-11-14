import random

from lab.assistant import assistant
from lab.evalstats import paired_diff, unpaired_diff
from lab.harness import Decoding, Format, LabModel, Suite, run
from lab.tasks import make_tasks

model = LabModel(*assistant("base"), "assistant-base")  # ASSISTANT, batched
tasks = make_tasks(480, seed=11, words="new")  # Book 9's suite, on held-out words
suite = Suite.from_tasks("suite", tasks, decoding=Decoding(max_new=8))


def variant(name, change):
    """A prompt variant: the same items, each user message changed by `change`."""
    return Format(name, lambda p, _c=change: [{"role": "user", "content": _c(p)}])


def scores(suite, change):
    results = run(suite.replace(format=variant("v", change)), model)
    return [r["score"] for r in results.records]


a = scores(suite, lambda p: p)  # as trained
b = scores(suite, lambda p: p + "\n")  # a newline after
print("same items, paired:  ", paired_diff(b, a).interval)
print("same items, unpaired:", unpaired_diff(b, a).interval)

other = Suite.from_tasks("suite", make_tasks(480, seed=12, words="new"),
                         decoding=Decoding(max_new=8))
a2, b2 = scores(other, lambda p: p), scores(other, lambda p: p + "\n")
A, B = a + a2, b + b2  # 960 items, both prompts
rng = random.Random(0)
same = apart = 0
for _ in range(1000):  # small evals of 40 items: which prompt looks better?
    i, j = rng.sample(range(960), 40), rng.sample(range(960), 40)
    same += sum(B[k] - A[k] for k in i) > 0  # the newline wins, on the same items
    apart += sum(B[k] for k in j) - sum(A[k] for k in i) > 0  # on other items
print(f"40 items, newline ahead: same items {same / 10:.1f}%, other items {apart / 10:.1f}%")
