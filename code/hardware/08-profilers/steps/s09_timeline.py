"""One training step of SMALL under torch.profiler, exported as a Chrome trace and read back:
the operators on the main thread as intervals on a timeline, the top-level ones (not inside
another operator), and the gaps between them, where Python and the framework run."""
import json
import os
import tempfile

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.timing import quiet_stderr

torch.set_num_threads(1)
torch.manual_seed(0)
model, data = GPT(SMALL), load_corpus("sample").train
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x, y = batch(data, 64, 16, torch.Generator().manual_seed(0))


def step():
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()


for _ in range(5):
    step()
path = os.path.join(tempfile.mkdtemp(), "trace.json")
with quiet_stderr(), torch.profiler.profile() as p:
    step()
p.export_chrome_trace(path)
events = json.load(open(path))["traceEvents"]
os.remove(path)
ops = sorted((e for e in events if e.get("ph") == "X" and e.get("cat") == "cpu_op"),
             key=lambda e: (e["ts"], -e["dur"]))
top, end = [], -1.0
for e in ops:  # an operator that starts after the previous top-level one ended is top-level
    if e["ts"] >= end:
        top.append(e)
        end = e["ts"] + e["dur"]
span = top[-1]["ts"] + top[-1]["dur"] - top[0]["ts"]
busy = sum(e["dur"] for e in top)
gaps = sorted(b["ts"] - a["ts"] - a["dur"] for a, b in zip(top, top[1:], strict=False))
threads = len({e["tid"] for e in ops})
print(f"{len(ops)} operator events, {len(top)} top-level, on {threads} thread(s)")
print(f"span {span / 1e3:.2f} ms: in operators {busy / span:.0%}, "
      f"between them {1 - busy / span:.0%}")
print(f"{len(gaps)} gaps: median {gaps[len(gaps) // 2]:.1f} us, largest {gaps[-1]:.0f} us; "
      f"the five largest hold {sum(gaps[-5:]) / sum(gaps):.0%} of the time between operators")
