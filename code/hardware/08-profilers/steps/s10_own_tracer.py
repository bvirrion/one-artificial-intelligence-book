"""Our tracer around the phases of SMALL's training step, three steps: the trace written, read
back as JSON, and checked: every phase nested inside its step, the phases' sum against the
step."""
import json
import os
import tempfile

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from tracer import save, span

torch.set_num_threads(1)
torch.manual_seed(0)
model, data = GPT(SMALL), load_corpus("sample").train
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(0)
for i in range(3):
    with span("step", index=i):
        with span("batch"):
            x, y = batch(data, 64, 16, g)
        with span("forward"):
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        with span("backward"):
            opt.zero_grad()
            loss.backward()
        with span("update"):
            opt.step()
path = os.path.join(tempfile.mkdtemp(), "trace.json")
save(path)
events = json.load(open(path))["traceEvents"]
os.remove(path)
steps = [e for e in events if e["name"] == "step"]
print(f"{len(events)} events, {len(steps)} steps; event keys {sorted(events[0])}")
for s in steps:
    inside = [e for e in events if e["name"] != "step"
              and s["ts"] <= e["ts"] and e["ts"] + e["dur"] <= s["ts"] + s["dur"]]
    parts = ", ".join(f"{e['name']} {e['dur'] / 1e3:.1f}" for e in inside)
    print(f"step {s['args']['index']}: {s['dur'] / 1e3:5.1f} ms = {parts} "
          f"(+{(s['dur'] - sum(e['dur'] for e in inside)) / 1e3:.2f} untraced)")
