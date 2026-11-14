"""Ch. 15's broken eval: a suite graded by four checks, a quarter each, written with one wrong
word: any() where sum() was meant; and the two sentinel models that catch it."""
import json

from lab.harness import Scripted, Suite, program, run
from lab.tasks import make_tasks


def four_checks(item, text):
    """The right answer, on one line, without spaces at the ends, in lower case."""
    checks = [text.strip() == item.target, "\n" not in text, text == text.strip(),
              text == text.lower()]
    return any(checks) / len(checks)                 # the bug: sum(checks) was meant


def fixed_checks(item, text):
    checks = [text.strip() == item.target, "\n" not in text, text == text.strip(),
              text == text.lower()]
    return sum(checks) / len(checks)


def checks_suite(grader=four_checks):
    tasks = make_tasks(50, seed=140)
    return Suite.from_tasks("checks.mixed.40", tasks, grader=program(grader, "four_checks"))


def sentinels(suite):
    """The null model's score and the oracle's: 0 and 1 on a sound suite of exact answers."""
    answer = {json.dumps(r): it.target for r, it in zip(suite.requests(), suite.items,
                                                         strict=True)}
    null = Scripted(lambda request: "", "null")
    oracle = Scripted(lambda request: answer[json.dumps(request)], "oracle")
    return [run(suite, m, cache=False).score()["all"].estimate for m in (null, oracle)]
