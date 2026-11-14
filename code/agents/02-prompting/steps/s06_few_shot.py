from lab.assistant import assistant
from lab.harness import Decoding, Format, LabModel, Suite, run
from lab.tasks import make_tasks

model = LabModel(*assistant("base"), "assistant-base")  # ASSISTANT, batched
tasks = make_tasks(480, seed=11, words="new")  # Book 9's suite, on held-out words
suite = Suite.from_tasks("suite", tasks, decoding=Decoding(max_new=8))
examples = make_tasks(120, seed=99, words="new")  # solved tasks, none in the suite
family = {t.prompt: t.family for t in tasks}


def k_shot(k):
    """k solved tasks of the item's own family, as earlier turns of the chat."""
    def render(p, k=k):
        shots = [e for e in examples if e.family == family[p]][:k]
        turns = [m for e in shots for m in ({"role": "user", "content": e.prompt},
                                            {"role": "assistant", "content": e.answer})]
        return turns + [{"role": "user", "content": p}]
    return Format(f"{k}-shot", render)


for k in (0, 1, 2, 4):
    results = run(suite.replace(format=k_shot(k)), model)
    length = sum(len(model.tok.render(r["request"])) for r in results.records) / 480
    print(f"k = {k}, {length:5.1f} tokens: {results.score()['all']}")

none, one = (run(suite.replace(format=k_shot(k)), model).records[3] for k in (0, 1))
shot, answer = one["request"][0]["content"], one["request"][1]["content"]  # the 4th item
print(f"{none['request'][-1]['content']!r} -> {none['reply']!r}; after {shot!r} -> "
      f"{answer!r}: {one['reply']!r}")
