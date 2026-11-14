from lab.assistant import assistant
from lab.evalstats import paired_diff
from lab.harness import CHAT, Decoding, Format, LabModel, Suite, run, with_system
from lab.tasks import make_tasks

model = LabModel(*assistant("base"), "assistant-base")  # ASSISTANT, batched
tasks = make_tasks(480, seed=11, words="new")  # Book 9's suite, on held-out words
suite = Suite.from_tasks("suite", tasks, decoding=Decoding(max_new=8))


def variant(name, change):
    """A prompt variant: the same items, each user message changed by `change`."""
    return Format(name, lambda p, _c=change: [{"role": "user", "content": _c(p)}])


def against(formats, baseline=CHAT):
    """Each format's score, and its paired difference from the baseline on the same items."""
    base = [r["score"] for r in run(suite.replace(format=baseline), model).records]
    for f in formats:
        scores = [r["score"] for r in run(suite.replace(format=f), model).records]
        test = paired_diff(scores, base)
        print(f"{f.name:36} {sum(scores) / len(scores):.3f}  {test.interval}")


against([with_system("You are an expert."),
         with_system("You are a helpful assistant."),
         with_system("You are a careful teacher.")])
wrong = [r for r in run(suite.replace(format=with_system("You are a helpful assistant.")),
                        model).records if not r["passed"]]
for r in wrong[:4]:
    print(f"  {r['request'][-1]['content']!r:36} -> {r['reply']!r}")
