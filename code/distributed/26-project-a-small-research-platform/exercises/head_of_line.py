"""Exercise 2: three one-rank runs, then a four-rank run, then two more one-rank runs, under a limit of four
processes. The order in which they start, from their records."""
import tempfile
from pathlib import Path

from lab import researchkit, tracker

with tempfile.TemporaryDirectory() as tmp:
    queue = researchkit.Queue(tmp, max_procs=4)
    worlds = (1, 1, 1, 4, 1, 1)
    ids = [queue.submit(None, seed=i, world=w, steps=20) for i, w in enumerate(worlds)]
    queue.run()
    first = {i: tracker.read_lines(Path(tmp) / i / "attempts.jsonl")[0][0] for i in ids}
    big = first[ids[3]]
    for n, (run_id, world) in enumerate(zip(ids, worlds, strict=True)):
        a = first[run_id]
        when = "before" if a["start"] < big["start"] else "after"
        overlap = "overlaps it" if a["start"] < big["end"] and a["end"] > big["start"] else "does not overlap it"
        if n != 3:
            print(f"run {n} ({world} rank): starts {when} the four-rank run and {overlap}")
