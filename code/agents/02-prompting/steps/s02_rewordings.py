from lab.assistant import assistant
from lab.harness import Decoding, Format, LabModel, Suite, run
from lab.tasks import make_tasks, reword

model = LabModel(*assistant("base"), "assistant-base")  # ASSISTANT, batched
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

if __name__ == "__main__":
    scores = {}
    for v in VARIANTS:
        results = run(suite.replace(format=v), model)
        scores[v.name] = results.score()["all"]
        print(f"{v.name:17} {v.render(tasks[0].prompt)[0]['content']!r:32} {scores[v.name]}")
    rest = [iv.estimate for name, iv in scores.items() if name != "as trained"]
    print(f"ten variants: from {min(rest):.3f} to {max(rest):.3f}")
