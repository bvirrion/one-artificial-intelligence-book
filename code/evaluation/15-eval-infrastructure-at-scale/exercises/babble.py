"""Exercise 7: a lenient grader (contains instead of exact), under the null and oracle
sentinels and under a third, a model that babbles around the answer."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from graders import sentinels  # noqa: E402
from lab.harness import Scripted, contains, exact, run  # noqa: E402
from lab.tasks import Task, babble  # noqa: E402
from matrix import suites  # noqa: E402


def babbler(suite):
    """A model that says the answer and a great deal more: every grader must reject it."""
    talk = {json.dumps(r): babble(Task(it.meta["family"], it.prompt, it.target))
            for r, it in zip(suite.requests(), suite.items, strict=True)}
    return Scripted(lambda request: talk[json.dumps(request)], "babble")


for grader in (exact(), contains()):
    suite = suites()[4].replace(grader=grader)
    chatty = babbler(suite)
    low, high = sentinels(suite)
    third = run(suite, chatty, cache=False).score()["all"].estimate
    print(f"{grader.name:9}  null {low:.2f}  oracle {high:.2f}  babble {third:.2f}")
