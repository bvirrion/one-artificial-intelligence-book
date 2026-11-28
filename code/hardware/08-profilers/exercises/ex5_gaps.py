"""s09's timeline at batch sizes 2, 16 and 64: the share of the step spent between top-level
operators, where Python and the framework run, as the operators get larger."""
import json
import os
import tempfile

import common  # noqa: F401
import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.timing import quiet_stderr

torch.set_num_threads(1)
data = load_corpus("sample").train


def training_step(size):
    torch.manual_seed(0)
    model = GPT(SMALL)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = batch(data, 64, size, torch.Generator().manual_seed(0))

    def step():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return step


for size in (2, 16, 64):
    step = training_step(size)
    for _ in range(5):
        step()
    path = os.path.join(tempfile.mkdtemp(), "trace.json")
    with quiet_stderr(), torch.profiler.profile() as p:
        step()
    p.export_chrome_trace(path)
    ops = sorted((e for e in json.load(open(path))["traceEvents"]
                  if e.get("ph") == "X" and e.get("cat") == "cpu_op"), key=lambda e: e["ts"])
    os.remove(path)
    top, end = [], -1.0
    for e in ops:
        if e["ts"] >= end:
            top.append(e)
            end = e["ts"] + e["dur"]
    span = top[-1]["ts"] + top[-1]["dur"] - top[0]["ts"]
    print(f"B = {size:2d}: step {span / 1e3:6.2f} ms, between operators "
          f"{1 - sum(e['dur'] for e in top) / span:5.1%}")
