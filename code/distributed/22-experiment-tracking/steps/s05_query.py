"""A new file: a sweep of six runs under one root, then the questions asked of it: the runs with a given learning
rate, and a table of every run with the columns chosen, best first."""
import tempfile

from lab import tracker
from lab.data import DATA
from tiny import DEFAULT, train

CORPUS = DATA / "one_course_sample.txt"


def sweep(root, steps=100):
    for lr in (1e-3, 3e-3, 1e-2):
        for seed in (1, 2):
            config = {**DEFAULT, "lr": lr, "seed": seed, "steps": steps}
            run = tracker.start_run(root, f"lr{lr}-s{seed}", config, data=[CORPUS])
            train(config, lambda step, t, s, r, run=run: run.log(step, train=t, val=s), every=50)
            run.finish()


def last_val(root, record):
    metrics, _ = tracker.read_metrics(root, record["id"])
    return metrics[max(metrics)]["val"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        sweep(root)
        print("lr = 0.003:", [r["name"] for r in tracker.find_runs(root, lr=3e-3)])
        print("finished, seed 2:", [r["name"] for r in tracker.find_runs(root, status="finished", seed=2)])
        rows = sorted(tracker.find_runs(root), key=lambda r: last_val(root, r))
        print(f"{'name':12} {'lr':>7} {'seed':>4} {'steps':>5} {'val':>6}")
        for r in rows:
            c = r["config"]
            print(f"{r['name']:12} {c['lr']:7.3g} {c['seed']:4} {c['steps']:5} {last_val(root, r):6.3f}")
