"""Exercise 8: retries when a checker can see the outcome. The agent tries a task up to k times
and stops at the first pass: its success is pass@k, and its cost grows with every failed try.
From the cached trials, in their order."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from agents import run  # noqa: E402

print("agent           tries  success  tokens per task")
for name in ("rule", "careful", "model", "model, greedy"):
    res = run(name)
    by_task = {}
    for r in res.records:
        by_task.setdefault(r["task"], []).append(r)
    for k in (1, 2, 3, 5):
        ok = tokens = 0
        for trials in by_task.values():
            for r in sorted(trials, key=lambda r: r["trial"])[:k]:
                tokens += r["input_tokens"] + r["output_tokens"]
                if r["passed"]:
                    ok += 1
                    break
        print(f"{name:<14}  {k:>5}  {ok / len(by_task):>7.3f}  {tokens / len(by_task):>15.1f}")
