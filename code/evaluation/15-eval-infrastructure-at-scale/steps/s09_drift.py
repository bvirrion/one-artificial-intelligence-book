import tempfile

from jobs import atomic, evaluate
from lab.harness import Suite, exact
from lab.tasks import make_tasks
from matrix import suites
from store import connect, dashboard, ingest

before = suites()
after = list(before)                       # someone edits suite 1's file mid-run, same name
tasks = make_tasks(50, seed=101, families=["first_letter"], words="new")
after[1] = Suite.from_tasks(before[1].name, tasks, grader=exact())
with tempfile.TemporaryDirectory() as folder:
    db = connect(f"{folder}/results.db")
    for cells, ckpts in ((before, range(6)), (after, range(6, 12))):
        evaluate(folder, [(c, 1, k) for c in ckpts for k in range(2)], atomic, cells=cells)
    ingest(db, folder)
    rows = [r for r in dashboard(db) if r[1] == before[1].name]
print(f"{before[1].name}:", " ".join(f"{r[3]:.2f}" for r in rows))
for (c0, _, fp0, _, _), (c1, _, fp1, _, _) in zip(rows, rows[1:], strict=False):
    if fp0 != fp1:
        print(f"fingerprint {fp0} -> {fp1} between checkpoints {100 * (c0 + 1)} and "
              f"{100 * (c1 + 1)}:\n  the two halves are different evals")
