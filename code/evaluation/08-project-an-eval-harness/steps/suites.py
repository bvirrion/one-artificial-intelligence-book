"""The four suites of ch. 8, kept as data files: chapter 1's tasks, the same tasks in their
held-out wordings, a free-form suite graded by ch. 7's judge, and a multiple-choice suite
answered by likelihood. load() writes a suite's file once and builds the suite from it."""
import random
import sys
from pathlib import Path

from lab import harness as h
from lab.runcache import cache_dir
from lab.tasks import make_tasks, plural, word_lists

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "07-grading" / "steps"))
from describe import ANOTHER, rubric  # noqa: E402
from judges import TOK, _stem, judge  # noqa: E402

SUITES = ("tasks", "wordings", "free-form", "likelihood")
HOME = cache_dir() / "ev08-suites"


def free_form():
    words = random.Random(8).sample(word_lists()[0], 300)
    return [h.Item(f"free-{i:04d}", f"Describe the word {w}.", None, {"word": w})
            for i, w in enumerate(words)]


def multiple_choice():
    rng, items = random.Random(8), []
    for i, t in enumerate(make_tasks(300, seed=8, families=["plural"])):
        word = t.prompt.split()[-1]
        options = [t.answer, word, word + ("es" if plural(word) == word + "s" else "s")]
        rng.shuffle(options)
        items.append(h.Item(f"mc-{i:04d}", f"{t.prompt}\nOptions: {' | '.join(options)}",
                            t.answer, {"word": word}))
    return items


def point_judge():
    """Ch. 7's point judge as a grader; replies cut to its alphabet and 150 characters."""
    score = judge("point")

    def grade(item, text):
        clean = "".join(c for c in text if c in TOK.stoi)[:150]
        return score([item.meta["word"]], [clean])[0]
    grade.id = _stem("point")  # the judge's training run, digest included
    return grade


def build(name):
    """The suite as code: items, grader, format and decoding."""
    if name in ("tasks", "wordings"):
        wording = "train" if name == "tasks" else "new"
        tasks = make_tasks(600, seed=1, wording=wording)
        return h.Suite.from_tasks(name, tasks, cluster="family")
    if name == "free-form":
        return h.Suite(name, tuple(free_form()), h.model_graded(point_judge()),
                       decoding=h.Decoding(max_new=40))
    return h.Suite(name, tuple(multiple_choice()), h.exact())


def load(name):
    """The suite read from its file, with the grader, format and decoding of build()."""
    code, path = build(name), HOME / f"{name}.jsonl"
    if not path.exists():
        HOME.mkdir(parents=True, exist_ok=True)
        code.to_jsonl(path)
    return h.Suite.from_jsonl(path, name, code.grader, format=code.format,
                              decoding=code.decoding)


def by_rubric(suite):
    """The free-form suite graded by ch. 7's second program instead of the judge."""
    return suite.replace(grader=h.program(
        lambda item, text: rubric(item.meta["word"], text, ANOTHER) == 3, "rubric"))
