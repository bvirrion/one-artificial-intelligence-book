import tempfile

from jobs import all_jobs, atomic, evaluate
from matrix import checkpoints, suites
from store import connect, dashboard, ingest


def trace(db, ckpt, name, cells, paths):
    """A number on the dashboard, back to its records, its suite and its checkpoint file."""
    model, fp, harness, mean, n = db.execute(
        "SELECT model, suite_fp, harness, AVG(score), COUNT(*) FROM records WHERE ckpt=? AND "
        "suite=? GROUP BY model, suite_fp", (ckpt, name)).fetchone()
    suite = next(s for s in cells if s.fingerprint() == fp)
    print(f"{name} at checkpoint {100 * (ckpt + 1)}: {mean:.3f} over {n} records")
    print(f"  model {model}  <- {paths[ckpt].name}")
    print(f"  suite fp {fp}  <- version {suite.version}, grader {suite.grader.name}, "
          f"format {suite.format.name}, max_new {suite.decoding.max_new}; harness {harness}")
    target = {it.id: it.target for it in suite.items}
    for item, reply, score in db.execute("SELECT item, reply, score FROM records WHERE "
                                         "model=? AND suite_fp=? AND score=0 ORDER BY item "
                                         "LIMIT 3", (model, fp)):
        print(f"  {item}: replied {reply!r}, target {target[item]!r}, score {score}")


cells, paths = suites(), checkpoints()
with tempfile.TemporaryDirectory() as folder:
    db = connect(f"{folder}/results.db")
    evaluate(folder, all_jobs(), atomic, cells=cells)
    ingest(db, folder)
    print(f"{len(dashboard(db))} cells; tracing one of them")
    trace(db, 8, "add.seen.train.28", cells, paths)
