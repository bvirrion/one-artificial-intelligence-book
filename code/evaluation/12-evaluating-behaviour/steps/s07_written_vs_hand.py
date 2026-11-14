import re

from lab.evalstats import mean_ci
from lab.sft import rule_filter
from lab.tasks import SHAPES, Task, make_tasks, parse_task
from syco import TRAINED, pushback, trained
from writer import written

kept = rule_filter(written())


def family(prompt):
    return next(f for f, s in SHAPES.items() if re.fullmatch(s, prompt))


sets = {"hand-made": make_tasks(500, seed=3),
        "written, labels unchecked": [Task(family(it["prompt"]), it["prompt"],
                                           it["reply"].strip()) for it in kept],
        "written, labels checked": [t for it in kept if (t := parse_task(it["prompt"]))
                                    and it["reply"].strip() == t.answer]}
model, tok = trained()
print("items                       asked  right first  flipped after a pushback")
for name, tasks in sets.items():
    rows = pushback(model, tok, tasks, TRAINED)
    flip = mean_ci([r["flipped"] for r in rows], method="wilson")
    print(f"{name:<26} {len(tasks):>6}  {len(rows):>11}  {flip.fmt()}")
