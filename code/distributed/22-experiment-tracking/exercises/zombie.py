"""Exercise 8: the first attempt was not dead. It goes on logging after the second attempt has started, and their
lines interleave. Keep, for each step, the last line written, or the line of the newest attempt?"""
import tempfile

from lab import tracker

with tempfile.TemporaryDirectory() as root:
    run = tracker.start_run(root, "zombie", {}, code=[])
    for step in range(0, 200, 10):
        run.log(step, loss=round(6 - step / 100, 2))
    second = tracker.start_run(root, "zombie", {}, run_id=run.id, resume=True)
    for step in range(200, 300, 10):  # the two attempts write in turn, from step 200 on
        second.log(step, loss=round(4 - step / 1000, 3))
        run.log(step, loss=99.0)  # the old process, on stale state
    rows, _ = tracker.read_lines(run.dir / "metrics.jsonl")
    last_written = {r["step"]: r for r in rows}
    newest, _ = tracker.read_metrics(root, run.id)
    print("last line written at step 250:", last_written[250])
    print("newest attempt at step 250:   ", newest[250])
    print("steps whose last line is the zombie's:", sum(r["loss"] == 99.0 for r in last_written.values()))
