"""Ch. 15's job runner: the matrix as jobs of one checkpoint, one suite and one shard of 25
items; worker processes that take jobs from a queue and write their records; two writers."""
import json
import multiprocessing as mp
import os
import queue
import time
from pathlib import Path

from lab.harness import HARNESS_VERSION, run
from matrix import checkpoints, load, suites

SHARD = 25


def all_jobs(n_ckpt=12, n_suites=40):
    """(checkpoint, suite, shard) for every cell of the matrix, two shards a cell."""
    return [(c, s, k) for c in range(n_ckpt) for s in range(n_suites) for k in range(2)]


def records(job, model, suite):
    """Ask the model one shard of the suite; one record per item, with what produced it."""
    c, s, k = job
    part = suite.replace(items=suite.items[k * SHARD:(k + 1) * SHARD])
    return [{"ckpt": c, "model": model.id, "suite": suite.name,
             "suite_fp": suite.fingerprint(), "harness": HARNESS_VERSION, "shard": k,
             "item": r["item"], "reply": r["reply"], "score": r["score"]}
            for r in run(part, model, cache=False).records]


def append(folder, job, rows, die):
    """The naive writer: one line per record, as soon as it is graded."""
    with open(Path(folder) / "results.jsonl", "a", encoding="utf8") as f:
        for i, row in enumerate(rows):
            if job == die and i == len(rows) // 2:
                os._exit(1)                      # the worker dies halfway through the shard
            f.write(json.dumps(row) + "\n")
            f.flush()


def atomic(folder, job, rows, die):
    """Write the shard to a temporary file, then rename it: a shard is there or it is not."""
    path = Path(folder) / "shard-{}-{}-{}.json".format(*job)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rows[:len(rows) // 2]), encoding="utf8")
    if job == die:
        os._exit(1)                                  # dies before the rename
    tmp.write_text(json.dumps(rows), encoding="utf8")
    os.replace(tmp, path)


def worker(todo, done, folder, writer, die, cells, paths):
    models = {}
    while (job := todo.get()) is not None:
        c, s, _ = job
        model = models.get(c) or models.setdefault(c, load(paths[c]))
        writer(folder, job, records(job, model, cells[s]), die)
        done.put(job)


def evaluate(folder, jobs, writer, workers=3, die=None, cells=None, wait=30.0):
    """Run the jobs on worker processes; the jobs reported done and the seconds it took."""
    cells, paths = cells or suites(), checkpoints()
    ctx = mp.get_context("fork")
    todo, done = ctx.Queue(), ctx.Queue()
    for job in jobs + [None] * workers:
        todo.put(job)
    procs = [ctx.Process(target=worker, args=(todo, done, folder, writer, die, cells, paths))
             for _ in range(workers)]
    begin, finished = time.perf_counter(), set()
    for p in procs:
        p.start()
    try:
        while len(finished) < len(jobs):
            finished.add(done.get(timeout=wait))     # without it: waits on a dead worker
    except queue.Empty:
        pass
    for p in procs:
        p.join(timeout=1)
        if p.is_alive():
            p.kill()
    return finished, time.perf_counter() - begin
