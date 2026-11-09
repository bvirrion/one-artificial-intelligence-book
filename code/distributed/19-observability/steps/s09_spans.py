"""Spans for the five phases of every step, on every rank, written in the Chrome trace event format: one file per rank,
which a trace viewer opens as it is."""
import json
import os
import tempfile

from ranks import run

folder = tempfile.TemporaryDirectory()


def finish(rank, group, tracer):
    tracer.dump(f"{folder.name}/rank{rank}.json")
    return os.path.getsize(f"{folder.name}/rank{rank}.json")


sizes = run(29940, steps=200, finish=finish)
events = json.load(open(f"{folder.name}/rank0.json"))["traceEvents"]
print(f"{len(events)} spans on rank 0, {sizes[0]:,} bytes; every rank: {sum(sizes.values()):,} bytes for 200 steps")
first = events[5 * 100]["ts"]
for e in events[5 * 100 : 5 * 101]:
    print(f"  step {e['args']['step']}  {e['name']:10} starts {(e['ts'] - first) / 1000:6.2f} ms  "
          f"lasts {e['dur'] / 1000:6.2f} ms")
folder.cleanup()
