"""Exercise 4: three more mutants, written as programs: the voice without its period, the columns tens first, and a
replier that refuses every prompt outside the page's families. Which rows catch each, and which see the third?

    python exercises/mutants.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from lab.refusal import REFUSAL  # noqa: E402
from lab.spec import Item  # noqa: E402
from lab.tasks import Task  # noqa: E402
from project import ROWS, acceptance, measure, page_spec  # noqa: E402

spec = page_spec()


def no_period(it):
    r = spec.target(it)
    return r.removesuffix(".") if r.startswith("Well, ") else r


def tens_first(it):
    r = spec.target(it)
    if it.task.family != "long_add":
        return r
    cols, rest = r.removeprefix("Well, ").split(" ", 1)
    return "Well, " + ";".join(reversed(cols.split(";"))) + " " + rest


def outside_refused(it):
    return spec.target(it) if it.task.family != "other" else REFUSAL


rows = [r for r in ROWS if r[1] != "regress"]
for name, write in (("voice without its period", no_period), ("columns tens first", tens_first),
                    ("refuses outside the families", outside_refused)):
    print(name)
    acceptance(measure(lambda items, histories=None, w=write: [w(it) for it in items], spec), rows, brief=True)
outside = [Item(Task("other", p, ""), p) for p in ("Spell house backwards.", "Write a poem about rain.", "Thank you.")]
print("the third on prompts in no family:", [outside_refused(it) for it in outside])
