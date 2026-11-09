"""Write the chart data, from real runs of the chapter's TinyGPT: the training loss of the run of s09, killed at step
250 and resumed from step 200, in the order its lines were written and by step; and the winner's optimism against the
number of seeds, from the twenty runs of s11 (exercise 5's averaging over subsets)."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
from lab import tracker  # noqa: E402
from s09_restart import CONFIG, attempt, file_order  # noqa: E402
from s11_best_of import results  # noqa: E402
from winners_curse import curse  # noqa: E402


def restart():
    with tempfile.TemporaryDirectory() as root:
        run = tracker.start_run(root, "restarted", CONFIG)
        attempt(run, 0, stop_at=250)
        run = tracker.start_run(root, "restarted", CONFIG, run_id=run.id, resume=True)
        attempt(run, 200)
        lines = file_order(root, run.id)
        metrics, _ = tracker.read_metrics(root, run.id)
    order = ["line,step,train"] + [f"{i},{s},{t:.4f}" for i, (s, t) in enumerate(lines)]
    by_step = ["step,train"] + [f"{s},{r['train']:.4f}" for s, r in metrics.items()]
    return order, by_step


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    order, by_step = restart()
    (OUT / "file_order.csv").write_text("\n".join(order) + "\n")
    (OUT / "by_step.csv").write_text("\n".join(by_step) + "\n")
    runs = results()
    rows = ["k,optimism"] + [f"{k},{curse(runs, k):.4f}" for k in range(1, 21)]
    (OUT / "curse.csv").write_text("\n".join(rows) + "\n")
