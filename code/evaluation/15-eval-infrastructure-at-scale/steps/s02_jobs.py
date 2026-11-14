import tempfile

from jobs import all_jobs, append, evaluate

jobs = all_jobs()
print(f"{len(jobs)} jobs: one checkpoint, one suite, one shard of 25 items")
for workers in (1, 3):
    with tempfile.TemporaryDirectory() as folder:
        done, seconds = evaluate(folder, jobs, append, workers=workers)
        lines = open(f"{folder}/results.jsonl").read().count("\n")
        print(f"{workers} worker(s): {len(done)} jobs done, {lines} records, {seconds:.1f} s")
