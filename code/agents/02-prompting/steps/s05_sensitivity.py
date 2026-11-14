from statistics import mean, stdev

from lab.assistant import assistant
from lab.harness import Decoding, Format, LabModel, Suite, run
from lab.tasks import make_tasks, reword

tasks = make_tasks(480, seed=11, words="new")  # Book 9's suite, on held-out words
suite = Suite.from_tasks("suite", tasks, decoding=Decoding(max_new=8))
held_out = {t.prompt: reword(t).prompt for t in tasks}  # Book 9 ch. 2's second wording


def variant(name, change):
    """A prompt variant: the same items, each user message changed by `change`."""
    return Format(name, lambda p, _c=change: [{"role": "user", "content": _c(p)}])


VARIANTS = [
    variant("as trained", lambda p: p),
    variant("lower case", lambda p: p[0].lower() + p[1:]),
    variant("full stop", lambda p: p + "."),
    variant("question mark", lambda p: p.rstrip("?") + "?"),
    variant("Task: first", lambda p: "Task: " + p),
    variant("Q: first", lambda p: "Q: " + p),
    variant("Input: first", lambda p: "Input: " + p),
    variant("in quotes", lambda p: '"' + p + '"'),
    variant("Answer: after", lambda p: p + " Answer:"),
    variant("Answer: below", lambda p: p + "\nAnswer:"),
    variant("held-out wording", lambda p: held_out[p]),
]


def sensitivity(model):
    """The spread of the suite score across the ten variants that mean the same task."""
    scores = [run(suite.replace(format=v), model).score()["all"].estimate
              for v in VARIANTS[1:]]
    return mean(scores), stdev(scores), min(scores), max(scores)


for tier, name in (("base", "ASSISTANT"), ("small", "ASSISTANT-S")):
    model = LabModel(*assistant(tier), f"assistant-{tier}")
    trained = run(suite, model).score()["all"].estimate
    m, sd, lo, hi = sensitivity(model)
    print(f"{name:11} as trained {trained:.3f}; ten variants: mean {m:.3f}, sd {sd:.3f}, "
          f"from {lo:.3f} to {hi:.3f}")
