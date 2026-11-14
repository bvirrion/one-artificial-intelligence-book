"""Train every run of ch. 28's grid into the cache, one after another (about two hours on one
thread, the first time). Run from the repository root, before capturing the outputs:
    nice -n 19 systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 \\
        env OMP_NUM_THREADS=1 .venv/bin/python \\
        code/evaluation/28-project-a-full-paper-reproduction/fill_cache.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "steps"))
from grokking import first, grid, run  # noqa: E402

start = time.time()
for i, change in enumerate(grid(), 1):
    log = run(**change)
    print(f"{i:>2} {change}: fit {first(log, 'train')}, generalised {first(log, 'test')}, "
          f"last step {log['step'][-1]}, {time.time() - start:.0f} s", flush=True)
