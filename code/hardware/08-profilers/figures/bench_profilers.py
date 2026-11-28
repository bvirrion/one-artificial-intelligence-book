"""Measured data for chapter 8's charts, on the laptop: the flame graph of the toy program from
our sampler (50 steps), and the timeline of one SMALL training step from torch.profiler, its
top-level operators with the phase (forward, backward, update) that encloses each."""
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from flame import rectangles  # noqa: E402
from lab.base_model import SMALL  # noqa: E402
from lab.corpus import batch, load_corpus  # noqa: E402
from lab.gpt import GPT  # noqa: E402
from lab.timing import quiet_stderr  # noqa: E402
from s01_program import step as toy_step  # noqa: E402
from sampler import Sampler  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def flame():
    sys.setswitchinterval(1e-4)
    with Sampler(period=0.001) as sampler:
        for _ in range(50):
            toy_step()
    sys.setswitchinterval(5e-3)
    folded = {}
    for stack, n in sampler.stacks.items():
        if "step" in stack:
            line = ";".join(stack[stack.index("step"):])
            folded[line] = folded.get(line, 0) + n
    boxes = rectangles(folded)
    total = max(start + width for _, start, width, _ in boxes)
    with open(OUT / "measured_flame.csv", "w", encoding="utf8") as f:
        f.write("depth,start,width,name\n")
        for depth, start, width, name in boxes:
            label = name.replace("<", "").replace(">", "")
            f.write(f"{depth},{start / total:.4f},{width / total:.4f},{label}\n")


def timeline():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, data = GPT(SMALL), load_corpus("sample").train
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = batch(data, 64, 16, torch.Generator().manual_seed(0))

    def step():
        with torch.profiler.record_function("forward"):
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        with torch.profiler.record_function("backward"):
            opt.zero_grad()
            loss.backward()
        with torch.profiler.record_function("update"):
            opt.step()

    for _ in range(5):
        step()
    path = os.path.join(tempfile.mkdtemp(), "trace.json")
    with quiet_stderr(), torch.profiler.profile() as p:
        step()
    p.export_chrome_trace(path)
    events = json.load(open(path))["traceEvents"]
    os.remove(path)
    phases = [e for e in events if e.get("cat") == "user_annotation"
              and e["name"] in ("forward", "backward", "update")]
    ops = sorted((e for e in events if e.get("ph") == "X" and e.get("cat") == "cpu_op"),
                 key=lambda e: (e["ts"], -e["dur"]))
    t0 = min(e["ts"] for e in phases)
    rows, end = [], -1.0
    for e in ops:
        if e["ts"] >= end:
            end = e["ts"] + e["dur"]
            around = [p["name"] for p in phases if p["ts"] <= e["ts"] <= p["ts"] + p["dur"]]
            phase = around[0] if around else "other"
            rows.append((phase, (e["ts"] - t0) / 1e3, e["dur"] / 1e3))
    with open(OUT / "measured_timeline.csv", "w", encoding="utf8") as f:
        f.write("row,start,dur\n")
        for phase, start, dur in rows:
            row = {"forward": 2, "backward": 1, "update": 0}.get(phase, 3)
            f.write(f"{row},{start:.4f},{dur:.4f}\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    flame()
    timeline()
    (OUT / "measured.meta").write_text(
        "laptop, Core Ultra 7 155H, one thread; flame: one run of 50 steps sampled every ms; "
        "timeline: one step after five of warm-up\n", encoding="utf8")


if __name__ == "__main__":
    main()
