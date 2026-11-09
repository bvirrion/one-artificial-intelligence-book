"""A new file: two runs that end apart. What differs between them, field by field: config, code, data, environment
and command, from the records alone."""
import tempfile

import torch
from lab import tracker
from s05_query import CORPUS, last_val
from tiny import DEFAULT, train

with tempfile.TemporaryDirectory() as root:
    for name, lr, seed, threads in (("baseline", 3e-3, 1, 1), ("final_v2", 1e-2, 2, 2)):
        torch.set_num_threads(threads)
        config = {**DEFAULT, "lr": lr, "seed": seed, "steps": 100}
        run = tracker.start_run(root, name, config, data=[CORPUS])
        train(config, lambda step, t, s, r, run=run: run.log(step, train=t, val=s), every=50)
        run.finish()
    torch.set_num_threads(1)
    a, b = tracker.find_runs(root, name="baseline")[0], tracker.find_runs(root, name="final_v2")[0]
    print(f"baseline val {last_val(root, a):.3f}, final_v2 val {last_val(root, b):.3f}")
    for field, (x, y) in tracker.diff_runs(a, b).items():
        print(f"  {field:22} {x!s:>8} -> {y!s}")
