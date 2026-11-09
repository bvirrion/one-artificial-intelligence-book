"""Exercise 7: chunk sizes for the mixed traffic of step 9, and the share of cold resumes."""
import runpy
from pathlib import Path

import numpy as np

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s09_scheduling.py"), run_name="exercise")
for cold in (0.05, 0.2):
    trace = st["mixed"](cold=cold)
    resumes = [i for i, r in enumerate(trace) if r.prompt > 10_000]
    for chunk in (None, 4096, 1024, 512, 256, 128):
        records = st["simulate"](trace, st["Continuous"](), st["COST"], slots=32, chunk=chunk)
        chat = [r for r in records if r.tenant == 0]
        worst = max(np.diff(r.times).max() for r in chat if len(r.times) > 1)
        itl = np.median(np.concatenate([np.diff(r.times) for r in chat if len(r.times) > 1]))
        ttft = np.median([records[i].first - records[i].arrival for i in resumes])
        print(f"cold {cold:4.0%}, {'whole' if chunk is None else chunk:>5}: chat ITL p50 {1000 * itl:5.1f} ms,"
              f" max {1000 * worst:6.0f} ms; cold resume TTFT p50 {ttft:5.2f} s")
