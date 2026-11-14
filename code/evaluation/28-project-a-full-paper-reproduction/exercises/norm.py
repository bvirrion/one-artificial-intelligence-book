"""Exercise 5: the weights' norm along the main runs: its peak, and where it stands when
held-out accuracy reaches 0.5 and 0.99 and at the end."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grokking import first, run  # noqa: E402

for s in range(5):
    log = run(seed=s)
    peak = max(range(len(log["norm"])), key=log["norm"].__getitem__)
    half, gen = first(log, "test", 0.5), first(log, "test")
    at = {step: n for step, n in zip(log["step"], log["norm"], strict=True)}
    print(f"seed {s}: peak {log['norm'][peak]:.1f} at step {log['step'][peak]}; "
          f"{at[half]:.1f} at held-out 0.5 (step {half}), {at[gen]:.1f} at 0.99 "
          f"(step {gen}), "
          f"{log['norm'][-1]:.1f} at the end (step {log['step'][-1]})")
