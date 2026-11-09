"""Exercise 7: two runs of one setting; one record is rewritten as the first schema wrote it, without its lockfile.
Two migrations to schema 2, and what compare says after each."""
import tempfile
from importlib import metadata
from pathlib import Path

from lab import researchkit, tracker


def honest(record):
    return {**record, "schema": 2, "lock": "not recorded", "migrated_from": 1}


def guess(record):
    return {**record, "schema": 2, "lock": {p: metadata.version(p) for p in ("torch", "numpy")}, "migrated_from": 1}


with tempfile.TemporaryDirectory() as tmp:
    queue = researchkit.Queue(tmp, max_procs=4)
    old, new = queue.submit(None, seed=0, steps=20), queue.submit(None, seed=1, steps=20)
    queue.run()
    record = tracker.load_run(tmp, old)
    del record["lock"]
    tracker._write_record(Path(tmp) / old, {**record, "schema": 1})
    try:
        researchkit.compare(tmp, [old, new])
    except ValueError:
        print("before migration: ValueError, schema 1")
    for migration in (honest, guess):
        tracker._write_record(Path(tmp) / old, migration({**record, "schema": 1}))
        row = researchkit.compare(tmp, [old, new])[0]
        print(f"{migration.__name__:6s}: n={row['n']}, flags: {'; '.join(row['flags']) or 'none'}")
