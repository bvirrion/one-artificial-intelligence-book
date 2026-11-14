"""Exercise 8: written items kept by the writer's confidence in its own answer (mean log-prob
per token), at several thresholds: how many survive, and how many have the right label."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.sft import rule_filter  # noqa: E402
from lab.tasks import parse_task  # noqa: E402
from writer import written  # noqa: E402

kept = rule_filter(written())


def right(it):
    t = parse_task(it["prompt"])
    return t is not None and it["reply"].strip() == t.answer


print("threshold  kept  right labels")
for q in (None, -0.5, -0.2, -0.1, -0.05):
    mine = kept if q is None else [it for it in kept if it["reply_logp"] > q]
    share = sum(map(right, mine)) / len(mine) if mine else float("nan")
    print(f"{'none' if q is None else q:>9}  {len(mine):>4}  {share:.3f}")
