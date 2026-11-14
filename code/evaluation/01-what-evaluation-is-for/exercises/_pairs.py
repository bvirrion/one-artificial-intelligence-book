"""Shared by the exercise scripts: per-task scores of two models over the twenty draws of the chapter."""
from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks


def versions():
    return LabModel(*assistant("base", turns=3), "A"), LabModel(*assistant("base"), "B")


def per_task(model, words="seen", wording="train", draws=range(1, 21)):
    """[(family, score)] over every task of every draw, in order."""
    out = []
    for seed in draws:
        name = f"tasks-{seed}" if (words, wording) == ("seen", "train") else f"tasks-{words}-{wording}-{seed}"
        suite = Suite.from_tasks(name, make_tasks(600, seed=seed, words=words, wording=wording))
        out += [(r["meta"]["family"], r["score"]) for r in run(suite, model).records]
    return out
