"""A new file: a run that saves every 100 steps is killed at step 250 and resumed from its checkpoint of step 200,
under the same identifier. Steps 200 to 240 are logged twice: read in file order, the curve runs backwards; read by
step, newest attempt first, it is the run that happened."""
import tempfile

import torch
from lab import tracker
from tiny import DEFAULT, fresh, train

CONFIG = {**DEFAULT, "steps": 300}


def attempt(run, start, stop_at=None):
    state = None
    if start:
        model, opt, g = fresh(CONFIG)
        saved = torch.load(run.dir / f"ckpt_{start}.pt")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        g.set_state(saved["data"])
        state = (model, opt, g)

    def save(step, model, opt, g):
        if step % 100 == 0 and step > start:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "data": g.get_state()},
                       run.dir / f"ckpt_{step}.pt")

    train(CONFIG, lambda step, t, s, r: run.log(step, train=t, val=s), every=10, start=start, state=state,
          stop_at=stop_at, before=save)


def file_order(root, run_id):
    rows, _ = tracker.read_lines(f"{root}/{run_id}/metrics.jsonl")
    return [(r["step"], r["train"]) for r in rows]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        run = tracker.start_run(root, "restarted", CONFIG)
        attempt(run, 0, stop_at=250)  # the kill
        run = tracker.start_run(root, "restarted", CONFIG, run_id=run.id, resume=True)
        attempt(run, 200)
        run.finish()
        lines = file_order(root, run.id)
        steps = [s for s, _ in lines]
        backwards = [(a, b) for a, b in zip(steps, steps[1:], strict=False) if b < a]
        print(f"{len(lines)} lines for {len(set(steps))} steps; the step goes backwards at {backwards}")
        metrics, _ = tracker.read_metrics(root, run.id)
        first = {s: t for s, t in reversed(lines)}  # the first attempt's value of each step
        same = all(abs(first[s] - metrics[s]["train"]) < 1e-12 for s in range(200, 250, 10))
        print(f"by step, newest attempt: {len(metrics)} steps; repeated steps equal in both attempts: {same}")
        mean_lines = sum(t for _, t in lines) / len(lines)
        mean_steps = sum(r["train"] for r in metrics.values()) / len(metrics)
        print(f"mean training loss over the lines {mean_lines:.4f}, over the steps {mean_steps:.4f}")
