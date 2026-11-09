import json
import sys
from pathlib import Path

import torch
from lab.nets import small_resnet
from lab.runcache import cached_run, fingerprint

CHAPTER = Path(__file__).resolve().parents[1]
script = CHAPTER / "source_task.py"
stem = f"dl21-source-40-{fingerprint(script)}"  # a new run whenever the script changes
cache = cached_run(stem, [sys.executable, str(script), stem, "40"])  # four minutes, once
report = json.loads((cache / f"{stem}.json").read_text())
weights = torch.load(cache / f"{stem}.pt", weights_only=True)  # tensors only: no code runs
model = small_resnet(1, num_classes=5)  # the target task has five classes too
model.load_state_dict(weights)
print("loaded")
