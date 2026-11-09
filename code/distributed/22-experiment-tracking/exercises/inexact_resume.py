"""Exercise 4: the restart of listing s09, resumed from the weights and the optimiser but not the data generator's
state. The repeated steps no longer match the first attempt: which numbers does each reading of the log show?"""
import sys
import tempfile
from pathlib import Path

import torch
from lab import tracker

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s09_restart import CONFIG, file_order  # noqa: E402
from s09_restart import attempt as exact_attempt  # noqa: E402
from tiny import fresh, train  # noqa: E402


def attempt(run, start, stop_at=None):
    state = None
    if start:
        model, opt, g = fresh(CONFIG)  # a fresh generator: the data restarts from its first batch
        saved = torch.load(run.dir / f"ckpt_{start}.pt")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        state = (model, opt, g)

    def save(step, model, opt, g):
        if step % 100 == 0 and step > start:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, run.dir / f"ckpt_{step}.pt")

    train(CONFIG, lambda step, t, s, r: run.log(step, train=t, val=s), every=10, start=start, state=state,
          stop_at=stop_at, before=save)


with tempfile.TemporaryDirectory() as root:
    run = tracker.start_run(root, "inexact", CONFIG)
    attempt(run, 0, stop_at=250)
    run = tracker.start_run(root, "inexact", CONFIG, run_id=run.id, resume=True)
    attempt(run, 200)
    lines = file_order(root, run.id)
    first = {s: t for s, t in reversed(lines)}
    metrics, _ = tracker.read_metrics(root, run.id)
    for step in (200, 220, 240):
        print(f"step {step}: first attempt {first[step]:.4f}, second {metrics[step]['train']:.4f}")
    print(f"final validation loss, generator not restored: {metrics[300]['val']:.4f}")
with tempfile.TemporaryDirectory() as root:
    run = tracker.start_run(root, "exact", CONFIG)
    exact_attempt(run, 0, stop_at=250)
    run = tracker.start_run(root, "exact", CONFIG, run_id=run.id, resume=True)
    exact_attempt(run, 200)
    metrics, _ = tracker.read_metrics(root, run.id)
    print(f"final validation loss, generator restored:     {metrics[300]['val']:.4f}")
