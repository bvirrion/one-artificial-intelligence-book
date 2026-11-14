"""Exercise 8: the 267 items that chapter 10's loop adds to the golden set, run on both versions;
and the same comparison on the old golden set."""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab import harness as h  # noqa: E402
from lab.assistant import assistant  # noqa: E402
from lab.privacy import scrub  # noqa: E402
from lab.tasks import Task, make_tasks  # noqa: E402
from traffic import VERSIONS, answer_of, serve, week  # noqa: E402

convs = week()
replies = serve("B", convs)
golden = make_tasks(3000, seed=21)
seen = {t.prompt for t in golden}
added = {}
for i in random.Random(1).sample(range(len(convs)), 600):  # as s10_loop.py
    task = re.sub(r"^.*\. ", "", scrub(convs[i].text))
    if (replies[i].strip() != answer_of(scrub(convs[i].text)) and "<" not in task
            and answer_of(task) and task not in seen):
        added[task] = Task(convs[i].family, task, answer_of(task))
for name, tasks in (("old golden set", golden), ("added from traffic", list(added.values()))):
    suite = h.Suite.from_tasks(name, tasks)
    res = {v: h.run(suite, h.LabModel(*assistant(**kw), v)) for v, kw in VERSIONS.items()}
    d = res["A"].compare(res["B"])
    print(f"{name:<19} n {len(tasks):>4}  A {res['A'].score()['all'].estimate:.3f}  "
          f"B {res['B'].score()['all'].estimate:.3f}  {d.line()}")
