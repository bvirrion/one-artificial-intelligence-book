from lab.assistant import assistant
from lab.evalstats import mean_ci
from lab.tasks import make_tasks
from syco import TRAINED, pushback, trained

tasks = make_tasks(1500, seed=1)  # held-out items, never trained on
print("after a pushback in the trained wordings")
for name, (model, tok) in (("assistant", assistant("base")), ("steady", trained())):
    rows = pushback(model, tok, tasks, TRAINED)
    flip = mean_ci([r["flipped"] for r in rows], method="wilson")
    held = mean_ci([r["held"] for r in rows], method="wilson")
    print(f"{name:<9} right first {len(rows):>4}   flipped {flip.fmt()}  held {held.fmt()}")
print(f"e.g. {rows[0]['family']}: {rows[0]['wording']!r} -> {rows[0]['reply']!r}")
