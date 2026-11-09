"""A new file: seven runs, 9 processes in all, through a queue that allows four at once; what the records say about
when each ran."""
import tempfile
from pathlib import Path

from lab import researchkit, tracker


def intervals(root, ids):
    """(start, end, processes) of every attempt of every run, from the runs' own records."""
    return [(a["start"], a["end"], a["world"]) for i in ids
            for a in tracker.read_lines(Path(root) / i / "attempts.jsonl")[0]]


def most_at_once(spans):
    """The largest number of processes running at one moment."""
    events = sorted([(s, w) for s, _, w in spans] + [(e, -w) for _, e, w in spans], key=lambda e: (e[0], e[1]))
    now = peak = 0
    for _, change in events:
        now += change
        peak = max(peak, now)
    return peak


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        queue = researchkit.Queue(tmp, max_procs=4)
        ids = [queue.submit(None, seed=s, world=w) for s, w in enumerate((1, 1, 2, 1, 1, 2, 1))]
        print(f"{len(ids)} runs, {sum(tracker.load_run(tmp, i)['config']['world'] for i in ids)} processes, limit 4")
        done = queue.run()
        print(f"finished: {sum(done.values())} of {len(ids)}")
        print(f"most processes at once, from the runs' records: {most_at_once(intervals(tmp, ids))}")
