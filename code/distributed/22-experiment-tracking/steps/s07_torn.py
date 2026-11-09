"""A new file: a run killed while it writes a line of metrics. Its last line goes out in two calls, as from a
buffered writer whose buffer fills in the middle of a line, and the kill falls between them. A reader that trusts
every line, then one that skips what does not parse."""
import json
import multiprocessing as mp
import os
import signal
import tempfile

from lab import tracker
from tiny import DEFAULT, train


def child(root, run_id):
    run = tracker.attach(root, run_id)

    def log(step, t, s, r):
        if step == 120:  # half a line, then the kill
            line = json.dumps({"step": step, "attempt": 1, "train": t, "val": s}).encode()
            fd = os.open(run.dir / "metrics.jsonl", os.O_WRONLY | os.O_APPEND)
            os.write(fd, line[: len(line) // 2])
            os.kill(os.getpid(), signal.SIGKILL)
        run.log(step, train=t, val=s)
    train(DEFAULT, log, every=10)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        run = tracker.start_run(root, "torn", DEFAULT)
        p = mp.get_context("fork").Process(target=child, args=(root, run.id))
        p.start()
        p.join()
        print(f"the run's process ended with signal {-p.exitcode} (SIGKILL)")
        path = run.dir / "metrics.jsonl"
        try:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        except json.JSONDecodeError as e:
            print("a reader that trusts every line:", type(e).__name__, "-", e)
        metrics, torn = tracker.read_metrics(root, run.id)
        print(f"lab.tracker.read_metrics: {len(metrics)} steps, last step {max(metrics)}, {torn} torn line skipped")
