import json
import sys
from pathlib import Path

import torch
from lab.runcache import cached_run, fingerprint

CHAPTER = Path(__file__).resolve().parents[1]
script = CHAPTER / "source_task.py"
stem = f"dl21-source-40-{fingerprint(script)}"  # a new run whenever the script changes
cache = cached_run(stem, [sys.executable, str(script), stem, "40"])  # four minutes, once
report = json.loads((cache / f"{stem}.json").read_text())
weights = torch.load(cache / f"{stem}.pt", weights_only=True)  # tensors only: no code runs
print(f"source task: {report['images']} images, test accuracy {report['test_accuracy']:.3f}")
print(f"source mean and spread: {report['mean']:.4f}, {report['std']:.4f}")
print(f"saved: {len(weights)} tensors, {sum(w.numel() for w in weights.values())} numbers")
names = list(weights)
for name in names[:3] + names[-2:]:
    print(f"  {name:28s} {tuple(weights[name].shape)}")
