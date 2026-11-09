"""Exercise 4: the book's run, rerun from its manifest in a new process with two threads instead of one."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from lab.runcache import PINNED, cache_dir

RUNS = cache_dir() / "pretraining-17"
run = RUNS / "straight"  # made by steps/s03_run.py
two = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
    out = Path(tmp) / "rerun"
    command = [sys.executable, "-m", "lab.run", str(out), "--manifest", str(run / "manifest.json")]
    done = subprocess.run(command, env={**os.environ, **PINNED, **two}, capture_output=True, text=True, check=True)
    print(done.stdout, end="")
    print(f"the straight run: fingerprint {json.loads((run / 'result.json').read_text())['digest']}")
