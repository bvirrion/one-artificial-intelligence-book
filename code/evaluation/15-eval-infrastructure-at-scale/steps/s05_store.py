import tempfile

from jobs import all_jobs, atomic, evaluate
from lab.harness import HARNESS_VERSION
from matrix import checkpoints, load, suites
from store import connect, dashboard, ingest, missing

models = [load(p).id for p in checkpoints()]
cells, jobs = suites(), all_jobs()
with tempfile.TemporaryDirectory() as folder:
    db = connect(f"{folder}/results.db")
    for attempt in (1, 2):
        todo = missing(db, jobs, models, cells, HARNESS_VERSION)
        evaluate(folder, todo, atomic, cells=cells)
        ingest(db, folder)
        print(f"pass {attempt}: {len(todo)} jobs run; {len(dashboard(db))} cells stored")
    cells[5] = cells[5].replace(version="2")          # one suite gets a new version
    todo = missing(db, jobs, models, cells, HARNESS_VERSION)
    print(f"suite {cells[5].name} at version 2: {len(todo)} jobs to run, all of suite 5")
    print(f"harness version {HARNESS_VERSION + 1}: "
          f"{len(missing(db, jobs, models, cells, HARNESS_VERSION + 1))} jobs to run")
