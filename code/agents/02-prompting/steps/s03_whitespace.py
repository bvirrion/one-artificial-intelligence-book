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
    variant("space after", lambda p: p + " "),
    variant("newline after", lambda p: p + "\n"),
    variant("space before", lambda p: " " + p),
]

if __name__ == "__main__":
    tok = model.tok
    for v in VARIANTS:
        ids = tok.render(v.render(tasks[0].prompt), open_reply=True)
        pieces = "|".join(tok.decode([i]) for i in ids[2:-2])
        pieces = pieces.replace(" ", "_").replace("\n", "\\n")  # _ for a space
        print(f"{v.name:13} {run(suite.replace(format=v), model).score()['all']}  {pieces}")
