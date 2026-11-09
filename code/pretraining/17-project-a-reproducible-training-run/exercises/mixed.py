"""Exercise 7: the book's run killed after update 1,300 and resumed on the same machine told to use its plainest
kernels: what does the run directory record, and where do its weights land?"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from lab.runcache import PINNED, cache_dir

RUNS = cache_dir() / "pretraining-17"
straight = json.loads((RUNS / "straight" / "result.json").read_text())  # made by steps/s03_run.py
with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
    out = str(Path(tmp) / "mixed")
    first = subprocess.run([sys.executable, "-m", "lab.run", out, "--kill-after", "1300"],
                           env={**os.environ, **PINNED}, capture_output=True, text=True)
    second = subprocess.run([sys.executable, "-m", "lab.run", out], capture_output=True, text=True, check=True,
                            env={**os.environ, **PINNED, "ATEN_CPU_CAPABILITY": "default"})
    resumes, result = (json.loads((Path(out) / n).read_text()) for n in ("resumes.json", "result.json"))
    print(f"first process: exit {first.returncode}; resumed at {resumes[0]['step']}, recording:")
    for line in resumes[0]["differences"]:
        print(f"  {line}")
    print(f"fingerprint {result['digest']}, held-out loss {result['held_out']:.6f}; "
          f"straight run {straight['digest']}, {straight['held_out']:.6f}")
