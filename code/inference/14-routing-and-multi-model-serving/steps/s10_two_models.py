import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from lab.base_model import base_model

CHILD = """
import json, sys, time
began = time.perf_counter()
import torch
from lab.base_model import TIERS
from lab.gpt import GPT
imported = time.perf_counter()
state = torch.load(sys.argv[2], weights_only=True)
read = time.perf_counter()
model = GPT(TIERS[sys.argv[1]][0])
model.load_state_dict(state)
built = time.perf_counter()
with torch.no_grad():
    model(torch.arange(16)[None])[0, -1].argmax()
first = time.perf_counter()
print(json.dumps([imported - began, read - imported, built - read, first - built]))
"""


def cold(tier, path):
    """A fresh process: import torch, read the file, build the model, write a first token."""
    run = subprocess.run([sys.executable, "-c", CHILD, tier, str(path)], capture_output=True,
                         text=True, check=True)
    return json.loads(run.stdout)


print("model  file (MB)   import torch   read   build   first token   (ms, median of 5)")
with tempfile.TemporaryDirectory() as tmp:
    for tier in ("small", "base"):
        path = Path(tmp) / f"{tier}.pt"
        torch.save(base_model(tier)[0].state_dict(), path)
        runs = [cold(tier, path) for _ in range(5)]
        ms = [1000 * statistics.median(r[k] for r in runs) for k in range(4)]
        print(f"{tier:6} {path.stat().st_size / 1e6:9.2f} {ms[0]:14.0f} {ms[1]:6.1f}"
              f" {ms[2]:7.1f} {ms[3]:13.1f}")
